# Deck 06 · Deuda científica
## Dónde puede mentir geoseek

<small>Meta: convertir cada debilidad en un experimento, y cada experimento en una historia para la entrevista</small>

---

## Por qué este deck es tu mejor arma

La pregunta 2 del ejercicio de Yale:

> *"One way you've seen (or can imagine) a geospatial ML model fooling its creators"*

Tienes **casos reales encontrados en tu propio código**. Eso vale más que cualquier ejemplo de libro, siempre que llegues con el experimento ya corrido.

---

## Inventario priorizado

| # | Problema | Gravedad | Experimento | Costo |
|---|---|---|---|---|
| D1 | Bandas de Prithvi equivocadas (red-edge en vez de NIR/SWIR) | <span class="warn">Alta</span> | Re-descargar HLS con B8A/B11/B12 y re-embeber | ~2 h |
| D2 | Token `time` (hora UTC) ≈ longitud | <span class="warn">Alta</span> | B1: probe solo con tiempo · B2: tiempo constante | min / ~1–2 h |
| D3 | Ablación con `[0,0,0,0]` fuera de distribución | Media | B2: valor neutro válido (p. ej. centroide) | (con B2) |
| D4 | Línea base bioclim mal especificada | <span class="warn">Alta</span> | B3: cuadrática + 19 bioclim | minutos |
| D5 | Sesgo de muestreo (potreros, caminos) | Alta | B5: covariable de accesibilidad | horas |
| D6 | Spatial CV sin buffer, 5 folds | Media | B4: buffer + 10 folds | minutos |
| D7 | Extrapolación en el demo | Media | B6: área de aplicabilidad | horas |
| D8 | Nubes y nodata dentro del chip | Media | Máscara SCL, umbral de ceros más estricto | horas |

---

## D1 · Bandas de Prithvi

**Qué pasa:** `config.json` de Prithvi nombra las bandas como HLS **L30** (B05 = NIR en Landsat). geoseek las pidió a la colección **S30**, donde B05–B07 son **red-edge**.

**Por qué no se notó:** el código corre, no da error y produce un AUC plausible (0.82).

**Arreglo:** `PRITHVI_BANDS = ["B02","B03","B04","B8A","B11","B12"]` para `hls2-s30`.

**Historia para la entrevista:**
> "AI-assisted code ran without errors and produced plausible numbers, but it fed Prithvi red-edge bands normalized with NIR statistics. Silent input bugs like this are why I check inputs against the model card, not just outputs against metrics."

---

## D2 · El reloj que delata la longitud

**Hipótesis:** Sentinel-2 cruza a ~10:30 hora solar local, así que

$$\text{hora UTC} \approx 10.5 - \text{lon}/15$$

En el área de estudio (América, lon −120 a −35) eso da ~13 a ~19 h UTC: la hora es un **proxy de la longitud** con resolución de ~15°.

**B1 (minutos):** probe con solo `[sin(hora), cos(hora), sin(semana), cos(semana)]` bajo el mismo spatial CV.
**B2 (~1–2 h):** re-embeber con `time` **y** `latlon` fijos en un valor válido constante.

Si B2 ≈ 0.85 → la afirmación "imagery-only" queda **demostrada**. Si cae → encontraste una fuga real.

---

## D4 · La línea base que perdió a propósito

- Logística lineal: $\text{logit}(p) = \beta_0 + \beta_1 \text{bio1} + \beta_2 \text{rh}$ → solo puede modelar "más es mejor" o "menos es mejor"
- Un nicho tiene **óptimo intermedio** → hace falta:

$$\text{logit}(p) = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \beta_3 x_1^2 + \beta_4 x_2^2 + \beta_5 x_1 x_2$$

- Eso es una **elipse** en el espacio ambiental: el modelo de **`xnicher`**

**B3:** cuadrática con bio1 + rh, luego con las 19 bioclim + elevación.
Si bioclim sube a ~0.75, la historia cambia de "los embeddings aplastan al clima" a "los embeddings **añaden** X sobre un SDM bien especificado". **Esa versión es más creíble.**

---

## D5 · ¿Nicho o "dónde hay vacas"?

- *R. microplus* es la garrapata **del ganado bovino**
- Los registros vienen de donde hay ganado **y** alguien muestreó (caminos, ranchos, laboratorios)
- En la imagen, un **potrero** se ve clarísimo

**El modelo podría estar detectando "paisaje ganadero accesible"**, que es parcialmente el nicho real (el hospedero), pero también el sesgo de muestreo.

**B5:** agregar distancia a caminos o % de pastizal como covariable, o usar background *target-group* (sitios muestreados para otras garrapatas).

Note: Esto es ecología, tu terreno. Ningún ingeniero de ML del comité lo vería. Úsalo.

---

## D6–D8 · Rápidos

**D6 Spatial CV:** k-means en grados crudos, sin buffer, 5 folds desiguales. → Probar bloques con buffer (`blockCV` en R) y 10 folds; reportar la sensibilidad.

**D7 Extrapolación:** 668 puntos de entrenamiento, 9,783 nodos puntuados. → **Área de aplicabilidad** (Meyer & Pebesma 2021): distancia en el espacio de features a los datos de entrenamiento; ocultar en el demo los nodos fuera del AOA.

**D8 Calidad del chip:** nubosidad a nivel de escena; chips con hasta 90 % de ceros aceptados. → Máscara SCL por chip, descartar chips con > 10 % de nube o nodata.

---

## Deuda de ingeniería (lo mínimo)

- [ ] Corregir el docstring de mean-pool (dice "incl. cls", el código lo excluye)
- [ ] Quitar el cliente E84 sin usar
- [ ] `config.yaml` con fechas, nubosidad, semillas, bandas
- [ ] Una sola semilla (`SEED` vs `random_state=0`)
- [ ] Avisar cuando se descarta un fold
- [ ] `Makefile`: `make fetch embed evaluate demo`
- [ ] Tests: forma de los embeddings, sin chips vacíos, folds disjuntos, **bandas = model card**
- [x] Manifiesto de items STAC (ya existe: `data/manifest_*.csv`)

---

## Formato del log de experimentos

Cada experimento en `LOG.md` del repo:

```markdown
## B1 · time-only probe  (2026-12-06)
Hipótesis: la hora UTC codifica longitud → AUC > 0.6 solo con tiempo
Setup: mismos 5 folds, logreg, features = time4
Resultado: AUC = ___ ± ___
Conclusión: ___
Cambio en README/demo: ___
```

**Tú interpretas.** Si el resultado te sorprende, eso también va al log.

---

## La historia final (¡con resultados reales ya corridos!)

- **Correlación hora UTC vs longitud:** $r = -0.9905$ (`time tokens only` = **0.595 AUC** por sí solos)
- **Clay `clay_nometa` (`time=0` y `latlon=0`):** **0.857 logreg / 0.872 RF** (¡coincide con el dropout de metadatos del 20 % usado en el pre-entrenamiento de Clay y mantiene el 100 % del AUC!)
- **Bioclim cuadrático (elipsoide `xnicher`):** sube de **0.509** a **0.597 AUC** (+0.088)
- **Prithvi con bandas HLS-S30 corregidas (`B8A/B11/B12`):** **0.839 RF / 0.777 logreg**
- **IDW esférico 3D + AOA (Meyer & Pebesma):** 97.7 % de los 9,783 nodos dentro del área de aplicabilidad

> "I built geoseek quickly with AI assistance. When I audited it line by line, I found problems the metrics hid: Prithvi was getting red-edge instead of NIR/SWIR bands, Clay's UTC hour correlated at r = −0.99 with longitude, the IDW interpolator had a Greenwich meridian shear, and my linear climate baseline was misspecified. I fixed every one, verified with `clay_nometa` that removing both time and location retains 0.86–0.87 AUC, added an Area-of-Applicability check, and put regression tests around it."
