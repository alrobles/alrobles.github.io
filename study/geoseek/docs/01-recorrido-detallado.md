# Recorrido Técnico Detallado de GeoSeek (Principio a Fin)

Este documento describe **exactamente** qué hace cada componente de **GeoSeek**, qué archivos entran y salen, qué formas (`shapes`) y tipos (`dtypes`) tienen los tensores en memoria y cómo se conectan el pipeline científico offline con la aplicación web en producción (`https://geodemo.ecoseek.org`).

---

## Visión Global de la Arquitectura

El proyecto se divide deliberadamente en **dos planos desacoplados**:

1. **Plano científico y de cómputo pesado (offline, scripts `00`–`06`):** consulta catálogos satelitales STAC, recorta cubos multiespectrales en proyección métrica UTM, ejecuta dos Vision Transformers congelados de ~300 M de parámetros en CPU (`Clay v1.5` y `Prithvi-EO-2.0-300M`), evalúa clasificadores bajo validación cruzada espacial en la esfera 3D y empaqueta matrices `.npz` y rasters PNG precalculados.
2. **Plano de servicio interactivo (online, `demo/`):** un servidor FastAPI sin PyTorch ni pesos del modelo (~330 MB RAM) que mantiene en memoria los vectores $L_2$-normalizados de los 9,783 nodos del área accesible $M$ y responde consultas de similitud de paisaje mediante un producto matriz-vector (`~1 ms`) más interpolación esférica IDW en tiempo real.

```mermaid
flowchart TD
  subgraph Offline ["1 · Pipeline Offline (CPU)"]
    S0["00_export_points.R<br/>xnicher::rhipicephalus<br/>points.csv (668) · env.csv · m_full.csv (9,784)"] --> S1["01_fetch_chips.py<br/>Planetary Computer STAC + stackstac<br/>chips/{clay,prithvi}/*.npz"]
    S1 --> S2["02_embed.py<br/>Encoders congelados (no_grad, eval)<br/>embeddings_{clay,clay_noll,clay_nometa,prithvi}.npz"]
    S2 --> S3["03_evaluate.py<br/>5 bloques KMeans en S² + LogReg/RF + controles<br/>metrics.csv · fold_assignments.npz"]
    S3 --> S4["04_figures.py<br/>study_area · auc_comparison · embedding_pca · example_chips"]
    S0 --> S5["05_build_demo_grid.py<br/>9,783 nodos de M → chips S2 + Clay nometa + thumbs JPG<br/>grid_embeddings.npz"]
    S2 --> S6["06_suitability.py<br/>Probe lineal + AOA (Meyer & Pebesma 2021)<br/>suitability_grid.npz · grid_suit.png"]
    S3 --> S6
    S5 --> S6
  end
  subgraph Online ["2 · Servidor en Vivo (geodemo.ecoseek.org)"]
    S5 --> APP["demo/app.py (FastAPI)<br/>E (9783×1024 float32, ||e||=1) + LONLAT_XYZ (9783×3)"]
    S6 --> APP
    APP <--> RAST["demo/raster.py<br/>cKDTree en S² + IDW (p=2, k=12) en malla Web-Mercator"]
    APP <--> UI["demo/static/index.html (Leaflet)<br/>AbortController + capas suit/sim + diagnóstico AOA"]
  end
```

---

## Etapa 0 · Exportación del Caso Ecológico (`scripts/00_export_points.R`)

- **Entrada:** objeto `rhipicephalus` incluido en el paquete R `xnicher` (Robles Fernández & Jiménez), que modela la garrapata del ganado bovino (*Rhipicephalus microplus*) en América (desde el sur de EE. UU. hasta el norte de Argentina/Uruguay).
- **Operación exacta:**
  1. Fija semilla reproducible `set.seed(20261011)`.
  2. Toma las **334 coordenadas de presencia** (`coords_occ`, `label = 1`).
  3. Muestrea sin reemplazo **334 puntos de background** (`label = 0`) dentro de los **9,784 nodos del área accesible $M$** (`coords_m`).
  4. Extrae para los mismos índices las dos variables ambientales del estudio original: `bio1` (temperatura media anual) y `rh` (humedad relativa).
- **Salidas en disco:**
  - `data/points.csv` (`668 filas × 4 cols`: `label, lon, lat, id` con `id = 1..668`).
  - `data/env.csv` (`668 filas × 4 cols`: `label, bio1, rh, id`).
  - `data/m_full.csv` (`9,784 filas`: coordenadas y clima de toda la malla $M$).

---

## Etapa 1 · Descarga y Recorte de Chips Satelitales (`scripts/01_fetch_chips.py`)

### 1.1 Conexión y búsqueda STAC (`best_items`)
- Abre el catálogo `https://planetarycomputer.microsoft.com/api/stac/v1` con `modifier=planetary_computer.sign_inplace` (añade tokens SAS temporales de Azure Blob Storage a cada URL de *asset* COG).
- Para cada punto $(\text{lon}, \text{lat})$, consulta una caja infinitesimal `bbox = (lon ± 1e-5, lat ± 1e-5)` en la ventana `2024-01-01/2025-07-01` con filtro `eo:cloud_cover < 40.0` y `max_items = 50` (con hasta 4 reintentos y *exponential backoff* ante límites HTTP 429).
- Ordena localmente los ítems devueltos de menor a mayor `eo:cloud_cover` y conserva los **6 mejores candidatos** (`n = 6`).

### 1.2 Reproyección métrica y recorte (`chip_from_item`)
1. Calcula el código **EPSG UTM** local del punto:
   $$\text{zone} = \left\lfloor \frac{\text{lon} + 180}{6} \right\rfloor + 1, \qquad \text{EPSG} = \begin{cases} 32600 + \text{zone} & \text{si } \text{lat} \ge 0 \\ 32700 + \text{zone} & \text{si } \text{lat} < 0 \end{cases}$$
2. Calcula la semiventana en metros con **1 píxel extra de margen** ($\text{half} = \frac{\text{size}\cdot\text{res}}{2} + \text{res}$) y la convierte a $(\Delta\text{lon}, \Delta\text{lat})$ dividiendo por $111\,320\text{ m/}^\circ$ y corrigiendo la convergencia de meridianos con $\cos(\text{lat})$.
3. Llama a `stackstac.stack([item], assets=bands, bounds_latlon=bounds, resolution=res, epsg=epsg, dtype=np.int16, fill_value=np.int16(0), rescale=False)`. Gracias al formato **COG**, GDAL/rasterio descarga únicamente los bloques internos (tiles de 512×512 px) que intersectan tu ventana de 2.5–6.7 km.
4. Ejecuta `.compute().values` y aplica un **recorte centrado exacto** `chip[:, y0:y0+size, x0:x0+size]`, garantizando dimensiones idénticas sin fallos por redondeo de rejilla.

### 1.3 Especificaciones por modelo y control de bordes vacíos
| Parámetro | `clay` | `prithvi` |
|---|---|---|
| Colección STAC | `sentinel-2-l2a` | `hls2-s30` |
| Bandas solicitadas | `B02,B03,B04,B05,B06,B07,B08,B8A,B11,B12` (10) | `B02,B03,B04,B8A,B11,B12` (6) |
| Significado físico | Visible + 3 Red-Edge + NIR ancho/estrecho + SWIR 1/2 | Blue, Green, Red, Narrow NIR, SWIR 1, SWIR 2 |
| Dimensiones (`C × H × W`) | `10 × 256 × 256` (`int16`) | `6 × 224 × 224` (`int16`) |
| Resolución (`GSD`) y huella | `10 m` → **2.56 × 2.56 km** | `30 m` → **6.72 × 6.72 km** |
| Cobertura lograda (de 668) | **668 / 668** | **667 / 668** (`id=635` sin escena en Guayanas) |

- **Filtro de calidad (`zero_frac`):** itera sobre los 6 ítems candidatos y acepta de inmediato el primero con `zero_frac <= 0.05` ($\le 5\%$ de píxeles en cero por borde de pasada). Si ninguno cumple $\le 5\%$, conserva el candidato de menor `zero_frac` siempre que sea $\le 0.50$; de lo contrario marca `empty_chips`.
- **Salidas:** `data/chips/{clay,prithvi}/<id>.npz` (con llaves `pixels`, `item_id`, `cloud`, `datetime`, `zero_frac`, `bands`) y `data/manifest_{clay,prithvi}.csv`.

---

## Etapa 2 · Inferencia en Modelos Fundacionales (`scripts/02_embed.py`)

Ambos encoders se cargan en modo evaluación (`eval()`, `requires_grad = False`, `torch.no_grad()`) en lotes de `batch = 16` sobre CPU.

### 2.1 Ruta Clay v1.5 (`run_clay`)
1. **Pesos y metadatos:** carga `checkpoints/clay_v15_encoder.pt` (`EmbeddingEncoder`: `img_size=256, patch_size=8, dim=1024, depth=24, heads=16`) y lee medias, desviaciones estándar, longitudes de onda $\lambda$ (en $\mu\text{m}$) y `gsd = 10` desde `vendor/clay/metadata.yaml`.
2. **Estandarización radiométrica:** por cada banda $b \in \{1..10\}$,
   $$\tilde{X}_b = \frac{X_b - \mu_b}{\sigma_b}$$
3. **Codificación cíclica de tiempo y ubicación (`clay_time_latlon`):**
   - Semana ISO $w \in [1, 52]$ y hora UTC fraccionaria $h = \text{hour} + \text{minute}/60$:
     $$\mathbf{t} = \left[\sin\left(\frac{2\pi w}{52}\right),\ \cos\left(\frac{2\pi w}{52}\right),\ \sin\left(\frac{2\pi h}{24}\right),\ \cos\left(\frac{2\pi h}{24}\right)\right] \in \mathbb{R}^4$$
   - Latitud $\phi$ y longitud $\lambda$ en radianes:
     $$\mathbf{g} = [\sin\phi,\ \cos\phi,\ \sin\lambda,\ \cos\lambda] \in \mathbb{R}^4$$
   - En modo `clay_nometa` (`zero_latlon=True, zero_time=True`), ambos vectores se fijan en `[0, 0, 0, 0]`, reproduciendo exactamente la máscara de ausencia de metadatos entrenada en el 20 % de los lotes durante el pre-entrenamiento de Clay.
4. **Forward pass paso a paso (lote $B$):**
   - `patches, _ = enc.to_patch_embed(pixels, waves)` → corta en $32\times 32 = 1024$ parches de $8\times 8$ px y proyecta con pesos generados dinámicamente por un *hypernetwork* sobre `waves`: tensor `(B, 1024, 1024)`.
   - `patches = enc.add_encodings(patches, time, latlon, gsd)` → suma la codificación posicional 2D sincos ajustada por `gsd` (`1016` dims) concatenada con `[time, latlon]` (`8` dims): tensor `(B, 1024, 1024)`.
   - `tokens = enc.transformer(torch.cat((cls_t, patches), dim=1))` → antepone el token aprendible `[CLS]` y atraviesa las 24 capas de *self-attention* + `LayerNorm` final: tensor `(B, 1025, 1024)`.
   - **Pooling:** `emb_cls = tokens[:, 0]` `(B, 1024)` y `emb_mean = tokens[:, 1:].mean(1)` `(B, 1024)`.

### 2.2 Ruta Prithvi-EO-2.0-300M (`run_prithvi`)
1. **Pesos:** instancia `PrithviViT(img_size=224, patch_size=(1,16,16), num_frames=1, in_chans=6, embed_dim=1024, depth=24, num_heads=16, coords_encoding=[])`. Carga `Prithvi_EO_V2_300M.pt` filtrando el prefijo `encoder.` y excluyendo `encoder.pos_embed` (que en el checkpoint tiene forma para 4 frames temporales), verificando estrictamente `missing == ["pos_embed"]` y `unexpected == []`.
2. **Preprocesamiento y máscara `nodata`:** estandariza con `mean`/`std` de `config.json` y sustituye cualquier píxel con valor crudo `0` o `-9999` por `1e-4` (convención `NO_DATA_FLOAT` de `vendor/prithvi/inference.py`).
3. **Forward pass:** `feats = enc.forward_features(batch_px)[-1]` produce `(B, 197, 1024)` ($1\text{ CLS} + 14\times 14 = 196$ parches de $480\times 480\text{ m}$), de donde extrae `emb_cls = feats[:, 0]` y `emb_mean = feats[:, 1:].mean(1)`.

- **Salidas:** `results/embeddings_{clay,clay_noll,clay_nometa,prithvi}.npz`, cada uno con `ids (N,)`, `emb_cls (N, 1024)` y `emb_mean (N, 1024)`.

---

## Etapa 3 · Evaluación bajo Bloques Espaciales (`scripts/03_evaluate.py`)

1. **Alineación estricta:** toma la intersección `common` de IDs presentes en todos los conjuntos (`n = 667`: 334 presencias y 333 puntos de background).
2. **Bloques espaciales en la esfera (`spatial_folds`):**
   - Transforma $(\lambda, \phi)$ a coordenadas cartesianas sobre la esfera unitaria $S^2 \subset \mathbb{R}^3$:
     $$\mathbf{u} = (\cos\phi\cos\lambda,\ \cos\phi\sin\lambda,\ \sin\phi)$$
   - Ejecuta `KMeans(n_clusters=5, n_init=20, random_state=20261011)` sobre $\mathbf{u}$, generando 5 bloques geográficos contiguos sin distorsión de proyección.
3. **Modelos evaluados (*probes*) dentro de cada fold $f \in \{0..4\}$:**
   - `logreg`: `make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))`.
   - `rf`: `RandomForestClassifier(n_estimators=300, random_state=20261011, n_jobs=8)`.
4. **Conjuntos de variables comparados:**
   - Embeddings puros (`1024-d`): `clay_cls`, `clay_mean`, `clay_noll_mean`, `clay_nometa_cls`, `clay_nometa_mean`, `prithvi_cls`, `prithvi_mean`.
   - Baselines climáticos: `bioclim linear` (`bio1, rh`, `2-d`) y `bioclim quad (ellipsoid)` (`bio1, rh, bio1², bio1·rh, rh²`, `5-d`).
   - Controles de fuga: `lonlat only` (`2-d`) y `time tokens only` (`4-d`).
   - Combinaciones: `clay_nometa_mean + bioclim (quad)` y `prithvi_mean + bioclim (quad)` (`1029-d`).
5. **Métricas y salidas:** calcula `roc_auc_score` y `average_precision_score` sobre las probabilidades predichas del bloque retenido en cada uno de los 5 folds, y escribe `results/metrics.csv` y `results/fold_assignments.npz`.

---

## Etapa 4 · Generación de Figuras (`scripts/04_figures.py`)

Lee `points.csv`, `fold_assignments.npz`, `metrics.csv` y los embeddings para exportar cuatro figuras de diagnóstico en `figures/`:
- `study_area.png`: distribución geográfica de los 5 folds espaciales diferenciando presencias (`^`) y background (`o`).
- `auc_comparison.png`: comparación `mean ± sd` de ROC-AUC entre LogReg y RF para todas las configuraciones.
- `embedding_pca.png`: proyección PCA 2D (`StandardScaler` + `PCA(2)`) de `clay_nometa (emb_mean)` frente a `prithvi (emb_mean)`.
- `example_chips.png`: composición en falso color infrarrojo (`NIR-R-G`, estiramiento percentil 2–98 %) en los puntos `id = 2, 200, 400`.

---

## Etapa 5 · Construcción de la Malla Completa $M$ (`scripts/05_build_demo_grid.py`)

Extiende la extracción a los **9,784 nodos** de `data/m_full.csv` (obteniendo **9,783 nodos con imagen válida**) mediante tres fases idempotentes y reanudables:
1. `fetch`: descarga chips Sentinel-2 L2A en `data/chips/grid/<id>.npz` y guarda `data/manifest_grid.csv`.
2. `embed`: procesa en bloques de 512 puntos con `run_clay(..., zero_latlon=True, zero_time=True)`, escribiendo puntos de control en `grid_emb_partial.npz` y consolidando el archivo final `demo/data/grid_embeddings.npz` (`78 MB`: `ids`, `lonlat`, `emb_mean`, `emb_cls`, `bio1`, `rh`, `datetime`).
3. `thumbs`: genera miniaturas `128×128` JPEG (`quality=82`) en falso color `NIR-R-G` (`bandas [6, 2, 1]`) en `demo/static/thumbs/<id>.jpg`.

---

## Etapa 6 · Superficie de Idoneidad y Área de Aplicabilidad (`scripts/06_suitability.py`)

1. **Entrenamiento del probe:** ajusta `StandardScaler + LogisticRegression(C=1.0)` sobre los 668 puntos etiquetados de `embeddings_clay_nometa.npz`.
2. **Cálculo del Área de Aplicabilidad (AOA, Meyer & Pebesma 2021):**
   - Estandariza los embeddings de entrenamiento y pondera cada dimensión $j \in \{1..1024\}$ por la importancia absoluta del clasificador lineal $w_j = |\beta_j| / \overline{|\beta|}$:
     $$\tilde{\mathbf{z}}_i = \mathbf{w} \odot \text{StandardScaler}(\mathbf{e}_i)$$
   - Estima la distancia par-a-par promedio $\bar{d}$ en el conjunto de entrenamiento.
   - Para cada fold espacial $f$, calcula la distancia de cada punto de validación a su vecino más cercano en los otros 4 folds ($d_{i,\text{CV}}$) y obtiene su Índice de Disimilitud $\text{DI}_i = d_{i,\text{CV}} / \bar{d}$.
   - Define el umbral máximo admisible sin extrapolación como el bigote superior de Tukey sobre los folds:
     $$\text{DI}_{\text{thresh}} = Q_{75}(\text{DI}_{\text{train}}) + 1.5 \cdot \text{IQR}(\text{DI}_{\text{train}}) \approx 0.867$$
3. **Puntuación de la malla (9,783 nodos):** calcula `prob`, `di` y la bandera booleana `aoa = (di <= thresh)` (`97.7 %` dentro del AOA; `2.3 %` extrapolado), guardando `demo/data/suitability_grid.npz` y renderizando el raster estático `demo/static/rasters/grid_suit.png` (+ `.json`).

---

## Etapa 7 · Servicio Web Interactivo (`demo/app.py`, `demo/raster.py`, `demo/static/index.html`)

### 7.1 Inicialización en memoria (`demo/app.py`)
Al iniciar `uvicorn`, carga `grid_embeddings.npz` y normaliza por filas:
$$\hat{\mathbf{E}}_i = \frac{\mathbf{E}_i}{\max(\|\mathbf{E}_i\|_2,\ 10^{-12})} \in \mathbb{R}^{9783 \times 1024}$$
y precalcula las coordenadas en la esfera unitaria $\mathbf{U} \in \mathbb{R}^{9783 \times 3}$ (`LONLAT_XYZ`). No importa `torch` ni carga pesos del encoder.

### 7.2 Interpolación IDW sobre la esfera y malla Web-Mercator (`demo/raster.py`)
Cuando se requiere convertir valores discretos en los 9,783 nodos a una imagen continua superpuesta en Leaflet (`idw_field`):
1. Construye un `scipy.spatial.cKDTree` sobre las coordenadas 3D en la esfera unitaria $\mathbf{U}$, donde la distancia cuerda entre dos puntos a ángulo central $\theta$ es $2\sin(\theta/2)$ (estrictamente isótropa en cualquier latitud y longitud, sin cizalla respecto a Greenwich).
2. Calcula el espaciado mediano al vecino más cercano de la malla: $d_{\text{med}} = \text{mediana}_i \|\mathbf{u}_i - \mathbf{u}_{\text{NN}(i)}\|_2$.
3. Genera una rejilla de píxeles uniforme en longitud $x$ y uniforme en la coordenada proyectada **Web-Mercator** $y = \operatorname{arcsinh}(\tan\phi)$, invirtiendo $\phi(y) = \arctan(\sinh y)$ para que `L.imageOverlay` de Leaflet no estire ni desplace verticalmente el raster entre $-35^\circ$ y $+35^\circ$.
4. Pondera los $k$ vecinos más cercanos con $w_j = d_j^{-2}$, y asigna `NaN` (alfa = 0, transparente) a toda celda cuyo nodo más cercano supere $3 \cdot d_{\text{med}}$.

### 7.3 Ciclo de vida de un clic en el navegador (`index.html` → FastAPI)
1. El usuario hace clic en $(\text{lat}, \text{lng})$. `AbortController` cancela cualquier consulta previa aún en vuelo y normaliza $\text{lng} \in [-180, 180]$.
2. Se disparan en paralelo:
   - `GET /api/similar?lon=...&lat=...&k=60`: ajusta al nodo más cercano maximizando $\mathbf{U}\mathbf{q}_{\text{xyz}}$, reporta la distancia geodésica `snap_km`, calcula $\mathbf{s} = \hat{\mathbf{E}}\hat{\mathbf{E}}_{q}$ en ~1 ms y extrae los 60 análogos más cercanos en $O(N)$ con `np.argpartition`.
   - `GET /api/similar_field?lon=...&lat=...`: obtiene (o recupera del `@lru_cache(maxsize=256)`) el PNG base64 interpolado con IDW junto con el rango exacto `[vmin, vmax]` de similitud coseno.
3. El mapa superpone en paneles ordenados (`suitPane 350 < dots 400 < simPane 450 < hitsPane 460`) la superficie continua, el marcador amarillo del nodo consultado y los 60 análogos coloreados sobre la misma escala `[vmin, vmax]`, mientras el panel lateral carga miniaturas `/thumbs/<id>.jpg`, metadatos `/api/meta/<id>`, advertencia `(outside AOA)` si `aoa == false` y aviso `snapped X km` si el clic ocurrió a más de 50 km de la malla.
