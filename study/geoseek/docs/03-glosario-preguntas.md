# Cuaderno de Conceptos y Preguntas de Estudio (GeoAI & Foundation Models)

Este documento acumula las definiciones y preguntas conceptuales clave trabajadas durante la semana de preparación, aterrizadas directamente en **Clay v1.5**, **Prithvi-EO-2.0** y **GeoSeek**.

---

## 1. ¿Qué es un esquema de ablación (*ablation study*)?

Un **esquema de ablación** (del inglés *ablation*, extirpar/desactivar) es un diseño experimental donde **quitas, apagas o neutralizas sistemáticamente componentes de un sistema uno por uno**, manteniendo fijos los datos y las particiones de validación, para medir cuánto aporta realmente cada pieza al desempeño o detectar fugas de información.

- **Si al quitar $X$ la métrica cae:** $X$ era una fuente real de señal (o una fuga que inflaba el score).
- **Si al quitar $X$ la métrica permanece igual:** el modelo no depende de $X$.

### Aplicación directa en GeoSeek (`02_embed.py` y `03_evaluate.py`)
| Variante | Imagen S2 | Token `time` | Token `latlon` | ROC-AUC (LogReg / RF) | Conclusión causal |
|---|:---:|:---:|:---:|---|---|
| `clay_mean` | Sí | Sí | Sí | `0.857 / 0.872` | Referencia con metadatos completos |
| `clay_noll` | Sí | Sí | `0` | `0.856 / 0.872` | Quitar GPS explícito no cambia nada, pero sigue vivo el reloj UTC |
| **`clay_nometa`** | Sí | **`0`** | **`0`** | **`0.857 / 0.872`** | **Sin GPS ni hora/semana, la imagen sostiene toda la señal** |
| `time tokens only` | No | Sí | `0` | `0.585 / 0.595` | La hora UTC sola filtra longitud ($r = -0.991$) |

> **Regla crítica:** apagar un componente no debe introducir valores fuera de distribución (*out-of-distribution*). En Clay, poner `time = [0,0,0,0]` y `latlon = [0,0,0,0]` simultáneamente es válido porque Clay entrenó exactamente esa máscara en el 20 % de sus lotes (`datamodule.py`).

> **Frase en inglés (entrevista):** *"An ablation study systematically removes or neutralizes individual components—like coordinate tokens, acquisition-time tokens, or pooling heads—under identical spatial CV splits to isolate where the predictive signal truly comes from."*

---

## 2. En un LLM un token es una palabra/subpalabra y se predice la siguiente. En Clay y Prithvi, ¿qué es un *token* y qué predicen?

En un Vision Transformer satelital (**ViT**), **un *token* es un recorte cuadrado de terreno (*patch*) con todas sus bandas espectrales apiladas, proyectado linealmente a un vector de $1024$ números**.

### A. Analogía exacta: LLM vs. Clay vs. Prithvi

| Aspecto | LLM (GPT / Claude / Gemini) | **Clay v1.5** (Sentinel-2, 1 fecha) | **Prithvi-EO-2.0-300M** (HLS) |
|---|---|---|---|
| **Entrada cruda** | Cadena de texto | Cubo $(10 \text{ bandas}, 256, 256)$ a $10\text{ m}$ | Cubo $(6 \text{ bandas}, T, 224, 224)$ a $30\text{ m}$ |
| **Unidad física de 1 token** | 1 subpalabra (~3–4 letras) | **1 parche de $8\times 8$ píxeles** ($80\times 80\text{ m}$ en el suelo) con sus **10 bandas** ($8\times 8\times 10 = 640$ valores) | **1 *tubelet* de $1\times 16\times 16$ píxeles** ($480\times 480\text{ m}$ en el suelo $\times 1$ fecha) con sus **6 bandas** ($1536$ valores) |
| **Cómo se vuelve vector** | Tabla de búsqueda (*embedding lookup*) por ID de vocabulario | Proyección lineal dinámica (pesos generados desde las longitudes de onda $\lambda$) $\to \mathbb{R}^{1024}$ | Convolución/proyección lineal 3D (`Conv3d`) $\to \mathbb{R}^{1024}$ |
| **Cuántos tokens tiene 1 muestra** | Longitud del texto ($N$ palabras) | $32 \times 32 = \mathbf{1024}$ tokens de parche + **1 token `[CLS]`** = **$1025$ tokens** | $14 \times 14 = \mathbf{196}$ tokens de parche (por fecha) + **1 token `[CLS]`** = **$197$ tokens** |
| **Cómo sabe el orden / posición** | Posición 1D en la oración (`1, 2, 3…`, p. ej. RoPE) | Posición **2D $(x, y)$** escalada por `gsd` ($10\text{ m}$) + `time` + `latlon` sumados a cada parche | Posición **3D $(t, y, x)$** senoidal determinista sumada a cada parche |
| **Atención (*self-attention*)** | **Causal (unidireccional):** el token $i$ solo mira hacia atrás ($\le i$) | **Bidireccional (2D completa):** cada parche mira a **todos** los demás parches a la vez | **Bidireccional (espacio-temporal):** cada parche mira a todos los demás en espacio y tiempo |
| **Tarea de pre-entrenamiento** | **Autorregresiva:** predecir el *siguiente* token $w_{t+1}$ | **Masked Autoencoding (MAE):** ocultar ~75 % de los parches al azar y **reconstruir los píxeles faltantes** | **Masked Autoencoding (MAE):** ocultar ~75 % de los *tubelets* y **reconstruir sus píxeles** |

### B. ¿Por qué NO es secuencial/autorregresivo como un LLM?
Un texto tiene una flecha natural de lectura (izquierda $\to$ derecha), pero **un paisaje en 2D no tiene un «siguiente píxel» natural**: un bosque al norte influye tanto en el potrero del sur como el sur en el norte, el este o el oeste.

Por eso Clay y Prithvi se entrenan como **rompecabezas enmascarados (MAE, más parecidos a BERT que a GPT)**:
1. Toman la cuadrícula de parches (p. ej., $1024$ cuadritos de $80\times 80\text{ m}$ en Clay).
2. **Esconden el 75 %** al azar y le entregan al encoder únicamente el **25 % visible**.
3. Todos los parches visibles se atienden entre sí **en todas direcciones** a través de 24 capas Transformer.
4. Un *decoder* ligero intenta **pintar de vuelta los píxeles multiespectrales de los parches tapados**.

### C. Los dos tipos de tokens que salen al final (y que usas en `02_embed.py`)
Cuando en inferencia pasas un chip completo (sin tapar nada), salen $1 + L$ vectores de dimensión $1024$:
- **Token `[CLS]` (`tokens[:, 0]`):** un token «comodín» sin píxeles propios que se pega al principio de la lista para que, tras 24 capas de atención contra todos los parches, acumule un resumen global de la escena (`emb_cls`).
- **Tokens de parche (`tokens[:, 1:]`):** los $1024$ (Clay) o $196$ (Prithvi) vectores actualizados, donde cada uno sigue representando su cuadrito de terreno pero ahora enriquecido con el contexto de todo el paisaje alrededor. Al promediarlos obtienes **`emb_mean`**.

> **Frase en inglés (entrevista):** *"Unlike autoregressive LLMs where a token is a subword predicted left-to-right, in ViT-based Earth observation models like Clay and Prithvi a token is a multi-spectral spatial patch—80-by-80 meters across 10 bands in Clay, or 480-by-480 meters across 6 bands in Prithvi—projected into a 1024-d vector. Because landscapes have no 1D causal order, they use bidirectional self-attention and are pre-trained via Masked Autoencoding, reconstructing ~75% randomly masked patches from the visible 25%."*


---

## 3. ¿Entonces Clay es más capaz que Prithvi por tener tokens más finos ($80\times 80\text{ m}$, 10 bandas vs. $480\times 480\text{ m}$, 6 bandas)?

**Sí en resolución espacial y riqueza espectral**, pero en ecología espacial eso equivale al clásico compromiso **grano vs. extensión (y tiempo) + costo computacional ($O(L^2)$)**. Ninguno domina universalmente al otro; cada uno optimiza un eje distinto:

| Eje de comparación | **Clay v1.5** (en S2 L2A) | **Prithvi-EO-2.0-300M** (en HLS) | ¿Quién gana y cuándo importa? |
|---|---|---|---|
| **Grano del píxel / token** | $10\text{ m/px}$ → token de **$80\times 80\text{ m}$ ($0.64\text{ ha}$)** | $30\text{ m/px}$ → token de **$480\times 480\text{ m}$ ($23.04\text{ ha}$)** | **Clay ($36\times$ más fino en área por token):** distingue potreros pequeños, cercas vivas, caminos, galerías riparias y bordes de bosque que en $23\text{ ha}$ salen promediados |
| **Riqueza espectral** | **10 bandas** (incluye las **3 Red-Edge** `B05–B07` + `B08` + `B8A`) | **6 bandas** (sin *Red-Edge*; solo equivalentes Landsat) | **Clay:** el *Red-Edge* ($705\text{–}783\text{ nm}$) es hipersensible a clorofila, estrés foliar y estructura de pastizales; además Clay acepta otros sensores (NAIP a $1\text{ m}$, radar Sentinel-1) gracias a su *hypernetwork* de longitudes de onda |
| **Extensión de contexto (*footprint*)** | $2.56 \times 2.56\text{ km}$ (**$6.55\text{ km}^2$**) | $6.72 \times 6.72\text{ km}$ (**$45.16\text{ km}^2$**) | **Prithvi ($6.9\times$ más área de paisaje):** captura contexto regional (fragmentación a escala de cuenca, matriz agrícola circundante, gradiente altitudinal) donde $2.56\text{ km}$ puede quedarse miope |
| **Dimensión temporal nativa** | **1 sola fecha** ($T = 1$) | **Multitemporal nativo** (entrenado con **$T = 4$ fechas** estacionales por muestra + revisita cada 2–3 días al unir Landsat y Sentinel) | **Prithvi** cuando importa la **fenología** (cultivos anuales, bosque caducifolio vs. perennifolio, inundaciones estacionales) o series históricas Landsat desde los años 80–90 |
| **Costo de atención $O(L^2)$** | $L = 1025 \implies L^2 \approx \mathbf{1.05\times 10^6}$ pares/capa (~25 min en CPU para 668 pts) | $L = 197$ ($T=1$) $\implies L^2 \approx \mathbf{3.88\times 10^4}$ pares/capa (~4 min en CPU para 668 pts) | **Prithvi ($27\times$ menos pares de atención en $T=1$):** mucho más ligero por escena, diseñado para reservar presupuesto de tokens a las 4 fechas ($4\times 196 = 784$ tokens) |

### ¿Por qué esa diferencia explica el resultado de GeoSeek (`0.86–0.87` vs. `0.78–0.84`)?
1. **Ecología de escala fina:** *Rhipicephalus microplus* está ligada a mosaicos ganaderos fragmentados (potreros, claros, bordes húmedos). Un token de **$0.64\text{ ha}$ ($80\times 80\text{ m}$) con *Red-Edge*** resuelve exactamente un potrero individual; en cambio, un token de **$23\text{ ha}$ ($480\times 480\text{ m}$)** mezcla en un solo vector potrero + fragmento de selva + cañada.
2. **En GeoSeek usamos $T = 1$ (una sola fecha):** es decir, evaluamos a Clay en su terreno fuerte (alta resolución espacial y espectral en una fecha) mientras dejamos apagada la principal ventaja de diseño de Prithvi (apilar 4 estaciones del año en un cubo espacio-temporal).

> **Frase en inglés (entrevista):** *"Clay's 80-meter tokens are 36 times finer in area than Prithvi's 480-meter tokens and include the three Sentinel-2 red-edge bands, which resolves smallholder pastures and forest edges—likely explaining Clay's edge on our single-date cattle-tick task. The trade-off is grain versus extent, time, and quadratic attention cost: Prithvi covers nearly 7× more landscape area per chip, runs ~6× faster at single-date inference because 197 tokens require 27× fewer attention pairs than 1,025, and was built to spend its token budget across four seasonal timestamps on the harmonized Landsat–Sentinel archive."*
