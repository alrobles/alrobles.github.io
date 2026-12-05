# GeoSeek
## Mapa general

Frozen Earth-observation foundation-model embeddings
para un problema ecológico real

<small>Deck 00 · objetivo: poder dibujar todo el sistema en un pizarrón</small>

---

## La pregunta científica, en una frase

> ¿Los **embeddings congelados** de un foundation model satelital contienen señal sobre **dónde aparece la garrapata del ganado** (*Rhipicephalus microplus*), y cuánta, comparados con el clima?

- No es un SDM nuevo: es un **probe de calidad de embeddings**
- Caso de estudio: el publicado en tu paquete R **`xnicher`** (JOSS)

Note: Si te preguntan "¿qué hiciste?", empieza aquí. Una frase, luego el pipeline.

---

## Las dos mitades del sistema

| Mitad | Qué es | Dónde corre |
|---|---|---|
| **Pipeline científico** (scripts 00–04) | Datos → embeddings → evaluación → figuras | Offline, CPU, ~1–2 h |
| **Demo web** (scripts 05–06 + `demo/`) | Explorar similitud y "suitability" en un mapa | FastAPI + Leaflet, sin modelo en vivo |

La clave del diseño: **todo lo caro se precalcula**; el demo solo hace álgebra lineal.

---

## El pipeline científico

| Paso | Script | Entrada → Salida |
|---|---|---|
| 00 | `00_export_points.R` | `xnicher` → `points.csv` (334 pres + 334 bg), `env.csv` |
| 01 | `01_fetch_chips.py` | punto → STAC → chip `.npz` (S2 para Clay, HLS para Prithvi) |
| 02 | `02_embed.py` | chip → encoder congelado → vector 1024-d |
| 03 | `03_evaluate.py` | vectores + etiquetas → AUC/AP con spatial CV |
| 04 | `04_figures.py` | resultados → figuras |

---

## El demo

| Paso | Script | Qué hace |
|---|---|---|
| 05 | `05_build_demo_grid.py` | 9,783 nodos de *M* → chip S2 → embedding Clay (lat/lon en cero) |
| 06 | `06_suitability.py` | probe entrenado en 668 pts → probabilidad por nodo |
| app | `demo/app.py` | clic → nodo más cercano → coseno contra todos |
| raster | `demo/raster.py` | valores en nodos → superficie IDW → PNG |

---

## Conceptos que tienes que dominar

1. **STAC** — cómo se buscan imágenes satelitales (deck 01)
2. **Sentinel-2 L2A vs HLS** — qué píxeles entran (deck 01)
3. **ViT + MAE** — qué es Clay / Prithvi por dentro (deck 02)
4. **Embedding, CLS vs mean-pool** — qué sale del modelo (deck 03)
5. **Linear probe + spatial CV + AUC** — cómo se evalúa (deck 04)
6. **Coseno, k-NN, IDW** — cómo funciona el demo (deck 05)
7. **Fugas y sesgos** — dónde puede mentir (deck 06)

---

## Resultados (README)

| feature set | AUC logreg | AUC RF |
|---|---|---|
| clay_mean | **0.853** | **0.869** |
| clay_noll_mean (lat/lon = 0) | 0.852 | 0.866 |
| prithvi_mean | 0.818 | 0.835 |
| lonlat only | 0.639 | 0.563 |
| bioclim (bio1 + rh) | 0.502 | 0.579 |

5 spatial folds, n = 667

---

## La lectura oficial… y la honesta

**Oficial:** Clay > Prithvi >> bioclim; la ablación de lat/lon casi no cambia nada → la señal viene de la imagen.

**Honesta (lo que verás en el deck 06):**
- El token `time` de Clay sigue codificando la **hora UTC** ≈ longitud
- Prithvi recibe **bandas equivocadas** (red-edge en vez de NIR/SWIR)
- La línea base bioclim es lineal sobre un nicho con forma de joroba
- "lonlat only" **debe** fallar bajo spatial CV: no prueba lo que parece

Note: No memorices esto todavía. Es para que sepas que el deck 06 existe y por qué importa.

---

## Ejercicio antes del siguiente deck

1. En una hoja, dibuja las cajas 00 → 06 y las flechas
2. Escribe en cada flecha **qué archivo** pasa de un paso al otro
3. Explícalo en voz alta **en inglés**, en menos de 90 segundos

> "GeoSeek takes occurrence points, pulls a satellite chip for each one via STAC, runs it through a frozen foundation model to get a 1024-dimensional embedding, and tests with a linear probe under spatially blocked cross-validation whether those embeddings separate presences from background."
