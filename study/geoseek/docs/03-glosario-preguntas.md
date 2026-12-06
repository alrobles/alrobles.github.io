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
