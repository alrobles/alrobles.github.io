# Deck 04 · Evaluación
## Linear probe, spatial CV, AUC

Código: `scripts/03_evaluate.py` (125 líneas)

<small>Meta: <b>reescribir este script completo sin IA</b>. Es la pieza que más te van a preguntar.</small>

---

## La tarea: presencia vs background

- **334 presencias**: registros de *R. microplus* (de `xnicher`)
- **334 background**: puntos al azar dentro del **área accesible M** (`set.seed(20261011)`)
- Etiqueta: 1 = presencia, 0 = background

<span class="warn">Background ≠ ausencia.</span> El background es "el ambiente disponible"; puede contener sitios con garrapata. Por eso el AUC máximo alcanzable es < 1, y el modelo responde *"¿en qué se distinguen los sitios con registro del ambiente disponible?"*, no *"¿dónde vive?"*.

Note: Es la distinción presence-background vs presence-absence de la literatura de SDM (Phillips, Elith). Tú la conoces mejor que el comité: úsala.

---

## Las features que se comparan

```python
sets = {
    "bioclim (bio1+rh)": bioclim[["bio1", "rh"]],   # 2 columnas
    "lonlat only":       pts[["lon", "lat"]],       # 2 columnas
    "clay_cls", "clay_mean", "clay_noll_mean",       # 1024 columnas c/u
    "prithvi_cls", "prithvi_mean",                   # 1024
    "clay+bioclim", "prithvi_mean+bioclim",          # 1026
}
```

- Se usa la **intersección de ids** presentes en todos los sets → n = 667
- Un punto de background en las Guayanas no tuvo escena HLS

---

## El probe

```python
PROBES = {
    "logreg": lambda: make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)),
    "rf": lambda: RandomForestClassifier(300, random_state=0, n_jobs=8),
}
```

- **Linear probe** = regresión logística sobre el embedding. Si un modelo **lineal** separa las clases, la información ya está "lista" en la representación
- `StandardScaler`: cada una de las 1024 dimensiones a media 0, std 1 → la regularización trata igual a todas
- `C=1.0`: regularización L2 (por defecto). Con 1024 features y ~530 puntos de entrenamiento, **sin regularización sobreajustaría**
- RF: control no lineal

<small>Las `lambda` crean un modelo nuevo en cada fold → no hay fuga de un fold al siguiente.</small>

---

## ¿Por qué el scaler va dentro del pipeline?

```python
make_pipeline(StandardScaler(), LogisticRegression())
clf.fit(X[tr], y[tr])        # el scaler aprende media/std SOLO del train
clf.predict_proba(X[te])     # y las aplica al test
```

Si escalaras **antes** de partir en folds, la media y la std incluirían el test → **fuga de datos** (pequeña, pero fuga).

Pregunta clásica de entrevista. Respuesta: *"Preprocessing must be fit inside the CV loop."*

---

## Spatial cross-validation

```python
def spatial_folds(coords, n=5):
    km = KMeans(n_clusters=n, n_init=20, random_state=SEED).fit(coords)
    return km.labels_
```

- **k-means sobre (lon, lat)** → 5 regiones contiguas
- Cada fold: entrena en 4 regiones, prueba en la 5ª

**¿Por qué no CV aleatorio?** Autocorrelación espacial: los puntos vecinos se parecen. Con CV aleatorio el test tiene "gemelos" en el train → AUC inflado. Spatial CV mide la **transferencia a regiones nuevas**.

---

## Lo que el spatial CV de geoseek NO hace

<span class="warn">1. Sin buffer.</span> Los puntos en la frontera entre dos clusters son vecinos pero caen en folds distintos → algo de fuga sigue habiendo.

<span class="warn">2. k-means en grados crudos.</span> Ignora que 1° de longitud mide menos lejos del ecuador (no escala por `cos(lat)`).

<span class="warn">3. Solo 5 folds de tamaños desiguales</span> → el ± es grande (≈ 0.05) y una sola región puede dominar.

<span class="warn">4. Folds descartados en silencio:</span> si un fold tiene < 10 puntos o una sola clase, se salta sin avisar.

Note: Alternativas a conocer: blockCV (R), spatial buffer leave-one-out, bloques de tamaño fijo según el rango de autocorrelación (variograma). Menciona blockCV: es de tu mundo.

---

## El loop de evaluación

```python
def evaluate(X, y, folds, probe="logreg"):
    aucs, aps = [], []
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        if te.sum() < 10 or len(np.unique(y[te])) < 2:
            continue
        clf = PROBES[probe]()
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y[te], p))
        aps.append(average_precision_score(y[te], p))
    return np.array(aucs), np.array(aps)
```

Se reporta **media ± std entre folds** (`np.std`: poblacional, ddof = 0).

---

## Las métricas

**ROC-AUC**: probabilidad de que una presencia al azar tenga un score mayor que un background al azar.
- 0.5 = azar · 1.0 = separación perfecta
- No depende del umbral ni de la prevalencia

**Average Precision (AP)**: área bajo la curva precision-recall.
- Su línea base = la prevalencia (aquí ≈ 0.5, porque las clases están balanceadas)
- Más útil cuando las clases están desbalanceadas

Note: El AUC por fold y luego promediado no es lo mismo que el AUC de todas las predicciones juntas (pooled). Ambos son válidos; sé consistente y dilo.

---

## Leer bien las líneas base

| Línea base | AUC | Lo que **parece** decir | Lo que **realmente** dice |
|---|---|---|---|
| lonlat only | 0.64 / 0.56 | "la ubicación sola no basta" | Bajo spatial CV, la región de test está **fuera** del rango de coordenadas del train → la ubicación **no puede** extrapolar. Está diseñada para fallar |
| bioclim | 0.50 / 0.58 | "el clima no sirve" | Logística **lineal** con 2 variables sobre un nicho con forma de **joroba** (óptimo intermedio) → modelo mal especificado |

**Mejor línea base:** términos cuadráticos (bio1², rh², bio1·rh). Eso es un **elipsoide**, justo lo que hace `xnicher`. Más las 19 bioclim.

---

## Qué SÍ demuestran los resultados

1. Los embeddings de Clay y Prithvi separan presencias de background **bastante mejor que el azar** en regiones no vistas (0.82–0.87)
2. Eso se sostiene con un probe lineal y con uno no lineal → la señal es robusta al tipo de clasificador
3. Agregar bio1 + rh a Clay no mejora → esas 2 variables no aportan información nueva **en esta forma**

**Qué NO demuestran todavía:** que la señal sea "solo imagen" (fuga por el tiempo), que Clay > Prithvi (bandas mal puestas), ni que sea nicho y no sesgo de muestreo (deck 06).

---

## Ejercicio principal (sin IA, ~1 h)

Reescribe `03_evaluate.py` desde un archivo vacío:

1. Lee `points.csv`, `env.csv` y `results/embeddings_clay.npz`
2. Une por `id`
3. Crea los 5 folds con k-means sobre lon/lat
4. Loop de folds: pipeline scaler + logreg, AUC por fold
5. Compara: (a) bioclim lineal, (b) **bioclim cuadrático**, (c) clay_mean
6. Bonus: repite con **CV aleatorio** y mide cuánto se infla el AUC

### Preguntas en voz alta
- Why spatial CV? What would random CV do here?
- Why is the scaler inside the pipeline?
- Why does a lon/lat-only model fail under spatial CV by construction?
