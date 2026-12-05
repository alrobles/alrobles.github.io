# Deck 05 · El demo
## Similitud, IDW y suitability

Código: `05_build_demo_grid.py`, `06_suitability.py`, `demo/app.py`, `demo/raster.py`

<small>Meta: reescribir `idw_field` y explicar por qué el servidor no necesita el modelo</small>

---

## Arquitectura

```
navegador (Leaflet)
   │  clic (lon, lat)
   ▼
FastAPI  demo/app.py            ← uvicorn :8600, detrás de Cloudflare
   │  carga UNA vez al iniciar: grid_embeddings.npz (9,783 × 1024)
   │  /api/similar        → k vecinos más parecidos
   │  /api/similar_field  → superficie de similitud (PNG base64)
   │  /rasters/*_suit.png → capa de suitability (estática)
   ▼
NumPy + SciPy (sin torch, sin pesos del modelo)
```

---

## Paso 05: construir la malla

- Fuente: los **9,784 puntos de M** de `xnicher` (`data/m_full.csv`)
- Para cada uno: chip S2 → embedding Clay **con lat/lon en cero** → miniatura NIR-R-G
- Fases reanudables: `fetch | embed | thumbs | all`; lo que ya existe se salta
- Salida: `demo/data/grid_embeddings.npz` con `ids`, `lonlat`, `emb_mean`, `emb_cls`, `bio1`, `rh`, `datetime`

Es **el mismo pipeline de 01 + 02**, aplicado a 15× más puntos.

---

## Similitud coseno

```python
E = z["emb_mean"].astype(np.float32)
E /= np.linalg.norm(E, axis=1, keepdims=True)    # cada fila con norma 1
...
sims = E @ E[qi]                                 # (9783,) en ~1 ms
```

$$\cos(a,b) = \frac{a\cdot b}{\|a\|\,\|b\|}$$

- Normalizar **una vez** al cargar → el coseno es un simple producto punto
- Mide la **dirección** del vector, no su magnitud → "paisajes que se parecen"
- 9,783 × 1024 floats ≈ 40 MB en RAM: cabe de sobra

---

## Ajustar el clic al nodo más cercano

```python
d = ((LONLAT[:, 0] - lon) * COSLAT) ** 2 + (LONLAT[:, 1] - lat) ** 2
qi = int(d.argmin())
```

- Distancia euclidiana con la longitud **comprimida por cos(lat)** → aproximación local razonable
- Fuerza bruta sobre 9,783 nodos: rápido de sobra, no hace falta un índice

---

## Top-k sin ordenar todo

```python
top = np.argpartition(-sims, k + 1)[:k + 1]   # los k+1 mayores, sin orden: O(n)
top = top[np.argsort(-sims[top])]             # ordena solo esos: O(k log k)
top = [p for p in top if p != qi][:k]         # quita el propio nodo
```

- `argsort` completo es O(n log n); `argpartition` es O(n)
- Se piden k + 1 porque el nodo consultado siempre es el más similar a sí mismo (cos = 1)

---

## IDW: de puntos a superficie

**Inverse Distance Weighting**: el valor en una celda es el promedio de los k nodos más cercanos, pesado por 1/d².

$$\hat z(x) = \frac{\sum_{i=1}^{k} w_i z_i}{\sum_{i=1}^{k} w_i}, \qquad w_i = \frac{1}{d(x, x_i)^{p}}, \quad p = 2$$

```python
tree = cKDTree(xy)                         # índice espacial
dist, idx = tree.query(gxy, k=k)           # k vecinos de cada celda
wts = 1.0 / np.maximum(dist, 1e-9) ** 2
field = (wts * values[idx]).sum(1) / wts.sum(1)
```

---

## La máscara: no inventar donde no hay datos

```python
med_nn = np.median(tree.query(xy, k=2)[0][:, 1])   # distancia típica entre nodos
near = dist[:, 0] <= 3.0 * med_nn                   # ¿hay un nodo cerca?
field = np.where(near, field, np.nan)               # si no, transparente
```

- `k=2` porque el vecino 1 de cada nodo es él mismo
- Celdas a más de 3× la separación típica → **NaN** → no se pintan
- Es honesto: el raster dice explícitamente "aquí no sé"

---

## Detalle de proyección

```python
# imageOverlay estira el PNG linealmente en Web-Mercator:
y0, y1 = _merc_y(s), _merc_y(n)
glat = _lat_of_merc_y(np.linspace(y0, y1, height))
```

- Leaflet dibuja en **Web Mercator (EPSG:3857)**: la latitud no es lineal en y
- La malla de muestreo es uniforme en **y de Mercator**, no en grados → el PNG queda alineado con el mapa base

Note: Es un detalle fino que muestra criterio. Si la malla fuera uniforme en latitud, el raster quedaría desplazado hacia los polos.

---

## Normalización de color (ojo)

```python
if vmin is None: vmin = np.nanmin(field)
if vmax is None: vmax = np.nanmax(field)
field = (field - vmin) / (vmax - vmin)
```

- **Similitud:** cada clic re-escala sus colores de su mínimo a su máximo → **amarillo = "lo más parecido de esta consulta"**, no un valor absoluto. Dos clics no son comparables por color
- **Suitability:** fijo en [0, 1] → sí es comparable

---

## Paso 06: suitability

```python
z = np.load("results/embeddings_clay_noll.npz")         # los 668 puntos
clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0))
clf.fit(z["emb_mean"], y)                               # entrena con TODO
prob = clf.predict_proba(grid["emb_mean"])[:, 1]        # puntúa 9,783 nodos
```

- Mismo probe que el deck 04, ahora con los 668 puntos
- El AUC honesto (0.85) viene del CV, **no de este ajuste**: el propio código lo comenta

---

## Lo que la capa de suitability NO es

<span class="warn">1. No es un SDM validado</span> (el demo lo dice, bien hecho).

<span class="warn">2. Extrapola sin avisar:</span> 668 puntos de entrenamiento, 9,783 nodos puntuados. No hay análisis de **área de aplicabilidad**: nodos con embeddings muy distintos a los de entrenamiento reciben una probabilidad igual de "segura".

<span class="warn">3. Datos de entrenamiento dentro de la malla:</span> los 334 background **son nodos de M** → ahí la superficie muestra predicciones in-sample.

<span class="warn">4. Probabilidad ≠ probabilidad de presencia:</span> con background balanceado 1:1, la escala depende de esa proporción arbitraria.

---

## Detalles de servidor que vale la pena saber explicar

- **Caché de campos** por nodo consultado (máx. 128, se descarta el más antiguo; un *FIFO*, no un LRU)
- **Cache-busting**: `?v=<mtime>` en la URL del PNG para que Cloudflare no sirva una versión vieja
- La llave del mapa base (CARTO) se sirve desde `/api/config`, no está en el HTML
- Sin estado y sin base de datos: reiniciar el servidor = volver a cargar el `.npz`

---

## Ejercicio (sin IA)

1. Reescribe `idw_field` en ~20 líneas: KD-tree, k vecinos, pesos 1/d², máscara por 3× la mediana
2. Pruébalo con 100 puntos al azar y `values = lat`: ¿la superficie es un gradiente norte-sur?
3. Cambia `p` de 2 a 1 y a 4: ¿qué pasa con los "ojos de buey" alrededor de cada punto?

### Preguntas en voz alta
- Why can the server answer similarity queries without loading the model?
- What does IDW assume, and when is it a bad choice? <small>(vs. kriging)</small>
- Why is the suitability layer not a species distribution model?
