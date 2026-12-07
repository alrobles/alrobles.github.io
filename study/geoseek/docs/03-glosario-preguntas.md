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


---

## 4. ¿Cómo se operan en la práctica Clay y Prithvi?

Operar cualquiera de los dos modelos consiste en cumplir estrictamente su **contrato de entrada** (bandas, resolución, normalización y tensores auxiliares), ejecutar el *forward pass* en PyTorch y elegir qué hacer con los tokens de salida según la tarea científica.

### A. Receta operativa lado a lado (exactamente como en `02_embed.py`)

| Paso operativo | **Clay v1.5** | **Prithvi-EO-2.0-300M** |
|---|---|---|
| **1. Instalación y pesos** | Paquete `claymodel` (`git+https://github.com/Clay-foundation/model.git`) + pesos `clay-v1.5.ckpt` de Hugging Face (`made-with-clay/Clay`; en GeoSeek extrajimos solo `model.encoder.*` a `clay_v15_encoder.pt`, 1.2 GB) | Archivo `prithvi_mae.py` + `config.json` + pesos `Prithvi_EO_V2_300M.pt` (1.3 GB) desde Hugging Face (`ibm-nasa-geospatial/Prithvi-EO-2.0-300M`), o vía el framework **TerraTorch** (`pip install terratorch`) |
| **2. Preparar el cubo de píxeles** | Tensor `float32` de forma `(B, C, H, W)` (p. ej. `(B, 10, 256, 256)` en S2 a $10\text{ m}$). **Cualquier subconjunto de bandas funciona** siempre que pases sus longitudes de onda exactas | Tensor `float32` de forma `(B, 6, T, 224, 224)` (o `(B, 6, 224, 224)` si $T=1$). **Tienen que ser exactamente las 6 bandas HLS en orden**: Blue, Green, Red, Narrow NIR (`B8A`), SWIR1 (`B11`), SWIR2 (`B12`) |
| **3. Normalización radiométrica** | Z-score por banda con `mean` y `std` de `metadata.yaml` para ese sensor (`(px - mean) / std`) | Z-score con `mean` y `std` de `config.json`, reemplazando píxeles `nodata` (`0` o `-9999`) por `1e-4` |
| **4. Empaquetar metadatos** | Construir un diccionario **`datacube`** con 5 llaves:<br>• `pixels`: `(B, C, H, W)`<br>• `waves`: `(C,)` longitudes de onda en $\mu\text{m}$<br>• `gsd`: `(1,)` metros/píxel (p. ej. `10.0`)<br>• `time`: `(B, 4)` `[sin/cos(week), sin/cos(hour)]` (o `[0,0,0,0]`)<br>• `latlon`: `(B, 4)` `[sin/cos(lat), sin/cos(lon)]` (o `[0,0,0,0]`) | En la variante base (`300M`): **ninguno** (`coords_encoding=[]`). *(Existe una variante separada `Prithvi-EO-2.0-300M-TL` que sí recibe `temporal_coords` `[año, día_juliano]` y `location_coords` `[lat, lon]`)* |
| **5. Congelar y poner en modo inferencia** | `emb.eval()`, `p.requires_grad = False` y contexto `with torch.no_grad():` | `enc.eval()`, `p.requires_grad = False` y `with torch.no_grad():` (descartando `encoder.pos_embed` de 4 frames si usas $T=1$) |
| **6. Ejecutar el *forward* y extraer vectores** | `patches, _ = enc.to_patch_embed(pixels, waves)`<br>`patches = enc.add_encodings(patches, time, latlon, gsd)`<br>`tokens = enc.transformer(cat(cls, patches))` → `(B, 1025, 1024)`<br>• `tokens[:, 0]` → `emb_cls`<br>• `tokens[:, 1:].mean(1)` → `emb_mean` | `feats = enc.forward_features(pixels)` → lista de 24 tensores `(B, 197, 1024)` (uno por capa Transformer)<br>`last = feats[-1]`<br>• `last[:, 0]` → `emb_cls`<br>• `last[:, 1:].mean(1)` → `emb_mean` |

### B. Mínimo código mental que debes recordar

```python
# --- CLAY v1.5 ---
emb.eval()
with torch.no_grad():
    patches, _ = enc.to_patch_embed(pixels, waves)          # (B, 1024, 1024)
    patches = enc.add_encodings(patches, time, latlon, gsd) # + pos(gsd) + meta
    tokens = enc.transformer(torch.cat([cls, patches], 1))  # (B, 1025, 1024)
    vec = tokens[:, 1:].mean(dim=1)                         # (B, 1024)

# --- PRITHVI-EO-2.0 ---
enc.eval()
with torch.no_grad():
    feats = enc.forward_features(pixels)[-1]                # (B, 197, 1024)
    vec = feats[:, 1:].mean(dim=1)                          # (B, 1024)
```

### C. Los 3 modos de operación en un centro como Yale YCGS

Cuando asesores a un investigador en Yale, elegirás uno de estos **tres modos de operación** según la tarea y el presupuesto de datos/cómputo:

1. **Modo 1 · Embeddings congelados a nivel de escena/punto (*Scene-level probing & search*, CPU o GPU — lo que hace GeoSeek):**
   - **Cuándo:** tienes decenas o pocos miles de puntos/parcelas (presencias de especies, encuestas de hogares, precios de bonos municipales) o quieres buscar paisajes análogos.
   - **Cómo:** colapsas los parches con `mean` o `CLS` a un vector `1024-d` y entrenas encima `LogisticRegression`, `RandomForest` o haces k-NN coseno. Cero GPU requerida para entrenar.
2. **Modo 2 · Mapas densos píxel a píxel (*Dense segmentation / regression*, requiere GPU + TerraTorch):**
   - **Cuándo:** el investigador necesita delinear polígonos exactos (huellas de inundación, cicatrices de incendio, clasificación de cultivos o techos).
   - **Cómo:** **NO promedias los parches**. Tomas las salidas espaciales de varias capas intermedias (p. ej., capas 6, 12, 18 y 24 usando `enc.prepare_features_for_image_model(feats)` en Prithvi, reacomodadas como mapas 2D `14×14` o `32×32`) y les conectas encima un **decoder convolucional tipo UperNet o UNet** entrenado con pérdida por píxel (usualmente vía **TerraTorch** + PyTorch Lightning, congelando el backbone o usando **LoRA**).
3. **Modo 3 · Exportación y servicio desacoplado (ONNX / matriz precalculada):**
   - **Cuándo:** vas a poner una herramienta web para usuarios no técnicos (como `geodemo.ecoseek.org`) o correr inferencia masiva estandarizada.
   - **Cómo:** o bien precalculas los embeddings una vez a `.npz` / Parquet / STAC-geoparquet (latencia de ~1 ms sin PyTorch en el servidor), o bien exportas el encoder con `claymodel.finetune.embedder.factory --onnx` para servirlo en ONNX Runtime.

> **Frase en inglés (entrevista):** *"In practice, both models are operated in three modes depending on the researcher's problem: first, frozen scene-level embeddings—normalizing chips with pretraining band stats, passing wavelengths and GSD to Clay or 6-band HLS cubes to Prithvi, and mean-pooling patch tokens for lightweight probes or k-NN search on CPU; second, dense pixel-level tasks via TerraTorch, reshaping intermediate patch tokens into 2D feature maps under a UperNet decoder with frozen weights or LoRA on GPU; and third, zero-model serving by precomputing normalized embeddings so web tools run as fast matrix-vector products."*


---

## 5. ¿Existen paquetes nativos de R para trabajar directamente con Clay o Prithvi?

En CRAN público no existía ninguno (todo `claymodel`, `terratorch` y `torchgeo` vive en Python), **hasta `rclay` (`alrobles.github.io/rclay`)**, que acabas de construir como interfaz **100 % nativa en R sobre C++ LibTorch (`{torch}` + `{safetensors}`), cero Python**, con paridad numérica verificada frente a PyTorch (`cos >= 0.9999999`, `max |Δ| <= 2.56e-7`), pesos `fp32`/`fp16` en Hugging Face (`alrobles/clay-v1.5-safetensors`), descarga STAC (`clay_fetch_chip`), `clay_embed()` sobre `terra::SpatRaster`, `clay_embed_patches()`, `metadata = "none"` libre de fuga UTC y `clay_aoa()` (Meyer & Pebesma 2021).

En general, existen **cinco patrones** para trabajar con EO Foundation Models desde R:

| Patrón en R | Paquetes de R involucrados | Cómo funciona y cuándo recomendarlo |
|---|---|---|
| **1. Consumir embeddings ya precalculados (Cero Python/GPU)** | `arrow`, `duckdb`, `sf`, `rstac` | Clay Foundation publica catálogos abiertos de embeddings en formato **GeoParquet** (p. ej. en *Source Cooperative*), y AlphaEarth está en Earth Engine (`rgee`). Desde R haces una consulta espacial con `duckdb`/`arrow` y obtienes la tabla de 1024 columnas directo en un `data.frame` |
| **2. Arquitectura desacoplada R ↔ CLI Python (el patrón de GeoSeek)** | `xnicher`, `terra`, `sf`, **`blockCV`**, **`CAST`** | R prepara el diseño muestral (`00_export_points.R`), delega a un script reproducible en Python solo el paso pesado (`STAC` + `ViT`), y R retoma la matriz de embeddings para modelado estadístico (`mgcv`, `glmnet`), bloques espaciales (`blockCV`) o el cálculo original de **Area of Applicability (`CAST::aoa()`)** de Hanna Meyer |
| **3. Puente directo en memoria con `reticulate`** | `reticulate`, `terra` | R levanta un entorno virtual de Python (`use_virtualenv()`), importa `torch` y `terratorch` (`terratorch$BACKBONE_REGISTRY`) o `claymodel`, convierte un `SpatRaster` de `terra` a `numpy` array y recibe el vector de vuelta en la misma sesión de RStudio/Positron |
| **4. Alternativa 100 % nativa en R (sin Clay/Prithvi)** | **`sits`**, `rstac`, `gdalcubes`, `torch`, `luz` | El paquete **`sits`** (en CRAN, INPE) construye cubos STAC desde Planetary Computer/AWS y entrena redes profundas nativas sobre `torch` en R (LibTorch en C++, sin Python), como `sits_tempcnn()` o `sits_lighttae()` para series de tiempo satelitales, aunque no carga los checkpoints ViT de Clay/Prithvi |

> **Ángulo estratégico para tu entrevista en Yale (tú mantienes 10 paquetes CRAN):**  
> Muchos profesores de ecología, economía y salud pública en Yale trabajan en R (`sf`, `terra`, `fixest`, `CAST`), pero los EO foundation models están en Python. Un paquete ligero en R (o plantilla de YCGS) que conecte `sf`/`terra` + `rstac` con embeddings vía GeoParquet o un puente limpio a `terratorch`/`ONNX` resuelve exactamente el cuello de botella de adopción en el campus.


---

## 6. ¿Cuáles son los paquetes principales de Python para GeoAI y Foundation Models? ¿Están en GitHub?

**Sí, prácticamente todo el stack moderno de GeoAI en Python es 100 % código abierto en GitHub** (y los pesos viven en **Hugging Face**). Se organiza en **cuatro capas** muy claras (marco con ✔ los que ya usas dentro de `geoseek`):

### Capa 1 · Modelos Fundacionales y Deep Learning Geoespacial
| Paquete | Repositorio en GitHub | Quién lo mantiene / Para qué sirve |
|---|---|---|
| **`terratorch`** | `https://github.com/torchgeo/terratorch` | Creado por IBM/NASA y hoy bajo la organización **TorchGeo** (PyTorch Foundation). Es el **estándar actual** para cargar, hacer *fine-tuning*, segmentación (UperNet/UNet) y LoRA con **Prithvi-EO-2.0**, **TerraMind**, **Clay** y **SatMAE** sobre PyTorch Lightning |
| **`torchgeo`** | `https://github.com/torchgeo/torchgeo` | Iniciado en Microsoft AI for Good (~4.3k ★). Es el equivalente a `torchvision` para satélites: muestreadores espaciales (`GeoDataset`, `RandomGeoSampler` que cruza tiles sin recortar archivos a mano), transformaciones multiespectrales y modelos pre-entrenados |
| **`claymodel`** ✔ | `https://github.com/Clay-foundation/model` | Implementación oficial de **Clay v1.5** (`Encoder`, `DynamicEmbedding` por longitud de onda, exportador ONNX). Pesos en Hugging Face: `made-with-clay/Clay` |
| **Prithvi-EO-2.0** ✔ | Código y pesos en Hugging Face (`ibm-nasa-geospatial/Prithvi-EO-2.0-300M`) e integrado nativamente en `terratorch` | Implementación `prithvi_mae.py` (NASA + IBM). En `geoseek` vendoreaste `prithvi_mae.py` directo desde su repositorio oficial de HF |
| **`geoai`** | `https://github.com/opengeos/geoai` | Paquete de alto nivel (Qiusheng Wu, Univ. of Tennessee, ~3.5k ★) que envuelve segmentación satelital, SAM geoespacial, detección de objetos y flujos docentes listos para talleres |

### Capa 2 · Catálogos STAC y Cubos de Datos en la Nube (sin bajar escenas enteras)
| Paquete | Repositorio en GitHub | Rol en el pipeline |
|---|---|---|
| **`pystac-client`** ✔ | `https://github.com/stac-utils/pystac-client` | Cliente estándar para buscar colecciones e ítems en cualquier API STAC (Planetary Computer, Earth Search AWS, NASA CMR-STAC) |
| **`planetary-computer`** ✔ | `https://github.com/microsoft/PlanetaryComputerExamples` (`planetary-computer-sdk-for-python`) | Firma automáticamente las URLs de Azure Blob Storage (`sign_inplace`) para leer COGs gratis |
| **`stackstac`** ✔ / **`odc-stac`** | `https://github.com/gjoseph92/stackstac` · `https://github.com/opendatacube/odc-stac` | Convierte ítems STAC en cubos `xarray` perezosos (*lazy* sobre Dask) reproyectados al vuelo (p. ej. a UTM). Nota técnica útil: `odc-stac` (Open Data Cube) es el reemplazo moderno más mantenido cuando `stackstac` da fricciones con versiones nuevas de `pandas`/`numpy` |

### Capa 3 · Rasters, Vectores y Geometría Base (el equivalente a `terra` + `sf` de R)
| Paquete en Python | Equivalente mental en R | Repositorio en GitHub |
|---|---|---|
| **`rasterio`** + **`rioxarray`** ✔ | `terra` / `stars` | `https://github.com/rasterio/rasterio` · `https://github.com/corteva/rioxarray` |
| **`xarray`** + **`zarr`** | `stars` / `gdalcubes` | `https://github.com/pydata/xarray` · `https://github.com/zarr-developers/zarr-python` |
| **`geopandas`** + **`shapely`** | `sf` + `geos` | `https://github.com/geopandas/geopandas` · `https://github.com/shapely/shapely` |
| **`pyproj`** | `sf::st_transform` (PROJ) | `https://github.com/pyproj4/pyproj` |

### Capa 4 · Validación Espacial y ML Tabular encima de Embeddings
| Paquete | Repositorio en GitHub | Rol |
|---|---|---|
| **`scikit-learn`** ✔ | `https://github.com/scikit-learn/scikit-learn` | Probes lineales (`LogisticRegression`), `RandomForest`, `StandardScaler`, métricas |
| **`verde`** / **`spacv`** | `https://github.com/fatiando/verde` | Bloques de validación cruzada espacial (`BlockKFold`) e interpolación geofísica en Python (equivalente parcial a `blockCV` de R) |

> **Tip de oro para la entrevista en Yale:** mencionar que **`TerraTorch` pasó a vivir bajo la organización `torchgeo/terratorch`** unificando los modelos de IBM/NASA (Prithvi, TerraMind) y Clay sobre `TorchGeo` demuestra que sigues el estado real del ecosistema en 2026 y sabes qué stack estandarizar para un centro universitario.
