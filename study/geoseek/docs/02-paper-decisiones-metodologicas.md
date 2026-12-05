# Evaluación Rigurosa de Embeddings Congelados de Modelos Fundacionales de Observación de la Tierra para Ecología Espacial: Diseño y Justificación Metodológica de *GeoSeek*

**Autoría de referencia (documento de estudio):** Ángel Luis Robles Fernández  
**Sistema de estudio:** *Rhipicephalus microplus* en el continente americano (`xnicher`) · **Modelos:** Clay v1.5 y Prithvi-EO-2.0-300M

---

## Resumen (*Abstract*)

Los modelos fundacionales de observación de la Tierra (*Earth-Observation Foundation Models*, EO-FMs) prometen comprimir imágenes satelitales multiespectrales en representaciones vectoriales reutilizables con pocos datos etiquetados. Sin embargo, aplicar estos modelos a datos de biodiversidad presenta riesgos severos de inflación métrica y variables de confusión silenciosas: autocorrelación espacial, codificación implícita de coordenadas a través de metadatos orbitales, desajustes espectrales entre sensores armonizados y líneas base ecológicas mal especificadas. En este documento presentamos y justificamos cada decisión metodológica e ingenieril detrás de **GeoSeek**, un flujo de trabajo reproducible en CPU y explorador interactivo de análogos ambientales que compara embeddings congelados de **Clay v1.5** (Sentinel-2 L2A) y **Prithvi-EO-2.0-300M** (HLS-S30) frente a modelos climáticos elipsoidales en una tarea presencia-vs-background ($n = 667$, 5 bloques espaciales en $S^2$). Para cada hiperparámetro, umbral radiométrico, proyección cartográfica, esquema de ablación y arquitectura de servicio se explicita **por qué se eligió esa opción frente a sus alternativas técnicas** y bajo qué condiciones debería preferirse otra vía.

---

## 1. Introducción y Alcance del Problema

### Decisión 1.1 · ¿Por qué formular el estudio como un *probe* de calidad de representación y no como un Modelo de Distribución de Especies (SDM) definitivo?
- **Elección:** Evaluar si los embeddings congelados contienen señal predictiva transferible entre regiones geográficas mediante clasificadores ligeros (*probes*), advirtiendo explícitamente que la superficie resultante **no** es un SDM validado.
- **¿Por qué esto y no reclamar un SDM operativo?**
  1. Un SDM ecológico riguroso exige acoplar dinámica temporal entre fecha de colecta y covariables, controlar el sesgo de esfuerzo de muestreo (p. ej., cercanía a carreteras o ranchos ganaderos) y calibrar prevalencia bajo supuestos explícitos (diagrama BAM de Soberón & Peterson, 2005).
  2. Reclamar un SDM a partir de registros agregados sin fecha frente a imágenes de 2024–2025 sería metodológicamente indefendible. En cambio, formularlo como un **benchmark de preparación de embeddings (*embedding readiness probe*)** aísla limpiamente una pregunta científica bien definida: *¿cuánta estructura de hábitat codifica la imagen satelital por sí sola frente al macroclima?*

---

## 2. Sistema de Estudio y Diseño Muestral

### Decisión 2.1 · ¿Por qué *Rhipicephalus microplus* y los datos de `xnicher` y no una descarga cruda de GBIF?
- **Elección:** Usar las 334 presencias curadas y el polígono/malla del área accesible $M$ (9,784 nodos) publicados en el paquete R `xnicher`.
- **¿Por qué esto y no descargar registros crudos de GBIF o iNaturalist?**
  1. **Control de calidad taxonómica y posicional:** GBIF crudo incluye duplicados espaciales, centroides de país/municipio, registros de museo mal georreferenciados y errores de identificación que contaminarían chips de 2.56 km. `xnicher` ya filtró y rarificó espacialmente las ocurrencias.
  2. **Comparabilidad directa con literatura propia:** permite contrastar los EO-FMs contra exactamente el mismo conjunto de puntos y covariables (`bio1`, `rh`) de un caso de estudio publicado y revisado.

### Decisión 2.2 · ¿Por qué muestrear el *background* dentro del área accesible $M$ y no en todo el continente o el globo?
- **Elección:** Extraer los 334 puntos de *background* exclusivamente dentro de $M$ (`rhipicephalus$coords_m`).
- **¿Por qué esto y no muestrear todo América o el mundo?**
  1. En teoría de nicho ecológico (Barve et al., 2011), muestrear *background* en regiones biogeográficamente inaccesibles para la especie (p. ej., tundra canadiense, desierto de Atacama hiperárido o cumbres andinas) infla artificialmente el ROC-AUC: cualquier modelo trivial distingue un glaciar de un potrero tropical ($\text{AUC} \to 0.99$) sin haber aprendido límites finos de hábitat.
  2. Restringir el *background* a $M$ obliga al modelo a discriminar **dentro del dominio histórico accesible**, haciendo la prueba mucho más exigente y honesta.

### Decisión 2.3 · ¿Por qué razón 1:1 balanceada ($334$ presencias + $334$ background) y no $10\,000$ puntos de background?
- **Elección:** Diseño balanceado 1:1 ($n = 668$).
- **¿Por qué esto y no $10\,000$ pseudo-ausencias como en MaxEnt clásico?**
  1. **Costo computacional y de I/O en CPU:** descargar y pasar $10\,000$ cubos multiespectrales por dos ViTs de 300 M de parámetros en CPU multiplicaría por $15\times$ el tiempo de experimentación (~7–10 h por corrida en lugar de ~25 min), frenando la iteración científica y las ablaciones.
  2. **Estabilidad de métricas:** ROC-AUC es invariante a la proporción de clases en expectativa, y en Average Precision (AP) una prevalencia 0.5 fija una línea base intuitiva ($\text{AP}_{\text{azar}} = 0.50$).
  3. **Cuándo cambiar a la alternativa:** si se buscara calibrar intensidades de un proceso puntual inhomogéneo (IPP/MaxEnt) sobre un servidor con GPU, usar toda la malla $M$ ($9\,783$ nodos) como cuadratura numérica reduciría la varianza de Monte Carlo del denominador.

---

## 3. Adquisición de Imágenes Satelitales y Preprocesamiento

### Decisión 3.1 · ¿Por qué Microsoft Planetary Computer (STAC + COG) y no Google Earth Engine, AWS Element84 o descarga de escenas completas?
- **Elección:** API STAC de Planetary Computer con firma SAS (`planetary_computer.sign_inplace`) y lectura de ventanas COG vía `stackstac`.
- **¿Por qué esto y no las alternativas?**
  1. **Frente a AWS Element84 (`sentinel-s2-l2a`):** el bucket S3 subyacente de Sentinel-2 L2A en AWS opera bajo *Requester Pays*; sin credenciales AWS facturables las lecturas por rango fallan silenciosamente (o devuelven ceros con `fill_value=0`), mientras que Planetary Computer firma gratuitamente cada asset mediante tokens SAS sin requerir cuenta de pago.
  2. **Frente a Google Earth Engine (GEE):** GEE exige autenticación propietaria vinculada a un proyecto de Google Cloud y cuotas de exportación por lotes, rompiendo la reproducibilidad *out-of-the-box* para un usuario externo que clona el repositorio.
  3. **Frente a descargar escenas SAFE completas (Copernicus Dataspace):** una escena Sentinel-2 L2A pesa ~0.8–1.1 GB ($110\times 110\text{ km}$); descargar 668 escenas implicaría ~650 GB de tráfico para usar apenas el $0.05\%$ de los píxeles ($2.56\times 2.56\text{ km}$). Los **Cloud-Optimized GeoTIFFs (COGs)** permiten leer por HTTP Range solo los tiles internos de 512×512 px necesarios (~270 MB totales en disco).

### Decisión 3.2 · ¿Por qué la ventana temporal `2024-01-01/2025-07-01` (18 meses) y no 1 mes, 12 meses, 5 años o las fechas históricas de colecta?
- **Elección:** `DATE_RANGE = "2024-01-01/2025-07-01"` (18 meses continuos).
- **¿Por qué esto y no otra ventana?**
  1. **¿Por qué no las fechas exactas de colecta de las ocurrencias?** Porque los registros agregados de biodiversidad en `xnicher` carecen de marca temporal de observación individual y muchos provienen de colectas previas a 2015–2017 (antes de que existieran Sentinel-2A/2B L2A global y HLS v2.0). Exigir coincidencia temporal descartaría la mayoría del dataset.
  2. **¿Por qué no una ventana corta (1–3 meses)?** El área de estudio abarca **ambos hemisferios** ($+35^\circ\text{N}$ a $-35^\circ\text{S}$) e incluye cinturones ecuatoriales hiperhúmedos (Chocó, cuenca amazónica, escudo guayanés) con cobertura nubosa persistente durante 6–9 meses al año. En 1–3 meses, decenas de puntos tropicales quedarían sin ninguna escena limpia (`no_item`), sesgando la muestra hacia zonas áridas.
  3. **¿Por qué 18 meses y no exactamente 12 meses?** Con 18 meses (`ene 2024 – jul 2025`) se garantiza al menos **una estación seca completa (e incluso temporada y media)** tanto en el hemisferio norte como en el hemisferio sur, maximizando la probabilidad de hallar una pasada libre de nubes (logrando **100 % de cobertura en S2** y **99.85 % en HLS**: 667/668 puntos).
  4. **¿Por qué no 5–8 años (2017–2025)?** Dos razones técnicas: (a) en enero de 2022 ESA cambió el *Processing Baseline* de Sentinel-2 (`PB 04.00`), introduciendo un desplazamiento radiométrico (`BOA_ADD_OFFSET = -1000`) y mejoras en Sen2Cor; mantenerse en 2024–2025 asegura **homogeneidad radiométrica** total del archivo; y (b) mezclar imágenes con 8 años de diferencia amplificaría el ruido por cambio reciente de uso de suelo (deforestación, urbanización).
  5. **Costo asumido (limitación documentada):** al elegir la escena más despejada dentro de 18 meses, las regiones estacionales tienden a ser fotografiadas en su estación seca local; por ello auditamos explícitamente el token temporal `week` en la Sección 4.

### Decisión 3.3 · ¿Por qué `eo:cloud_cover < 40 %` + ordenar por menor nubosidad y no `< 5 %`, `< 10 %`, `< 80 %` o un compuesto mediano por píxel?
- **Elección:** Filtrar catálogo con `eo:cloud_cover < 40.0`, ordenar de menor a mayor nubosidad y tomar la primera escena válida entre las 6 más limpias.
- **¿Por qué `< 40 %` y no `< 5 %` o `< 10 %`?**
  1. `eo:cloud_cover` es un metadato **a nivel de gránulo completo ($110 \times 110\text{ km} = 12\,100\text{ km}^2$)**, no a nivel de tu chip de $2.56 \times 2.56\text{ km}$ ($6.55\text{ km}^2$). En paisajes costeros, montañosos o amazónicos, es habitual que el gránulo entero tenga 25–35 % de cúmulos orográficos mientras el valle donde cae el punto está despejado.
  2. Un umbral estricto como `< 5 %` o `< 10 %` provoca **censura selectiva por clima** (*missing not at random*, MNAR): elimina sistemáticamente bosques nubosos y selvas húmedas mientras conserva el 100 % de matorrales semiáridos. Con `< 40 %` como techo de admisión **combinado con** `sort(eo:cloud_cover)`, en zonas secas sigues obteniendo escenas de **`0.0 %` de nubes**, pero en regiones húmedas no pierdes el punto.
- **¿Por qué no `< 80 %` o sin techo?** Por encima de ~40 % de nubosidad de escena crece drásticamente la probabilidad de que el propio recorte central caiga bajo cirros semitransparentes o sombras de nube no detectadas, degradando la reflectancia de superficie.
- **¿Por qué una escena única (*best single scene*) y no un mosaico mediano multitemporal con máscara SCL?**
  1. Los modelos fundacionales MAE (**Clay** y **Prithvi**) fueron pre-entrenados sobre **escenas reales individuales** con textura espacial coherente, no sobre compuestos sintéticos pixel-a-pixel. Un mosaico mediano mezcla píxeles de distintas fechas y ángulos solares, creando bordes artificiales de fenología y suavizando texturas de alta frecuencia que los parches ViT ($8\times 8$ px) explotan.
  2. Además, calcular medianas multitemporales con banda `SCL` para 9,783 nodos requeriría descargar 10–20 escenas por nodo (~100 GB+ de lectura COG).
  3. **Mejora futura recomendable:** mantener una sola escena real, pero evaluar la banda `SCL` (en S2) o `Fmask` (en HLS) **dentro del chip de 2.56 km** para descartar escenas donde una nube aislada cayó justo sobre el punto aunque el gránulo tuviera `< 5 %`.

### Decisión 3.4 · ¿Por qué `MAX_ZERO_FRAC = 0.05` y `HARD_ZERO_FRAC = 0.50` y no `0.90` ni `0.00`?
- **Elección:** Preferir escenas con $\le 5\%$ de ceros y rechazar $> 50\%$.
- **¿Por qué esto y no las alternativas?**
  1. **¿Por qué fallaba `0.90` (valor inicial antes de la auditoría)?** `0.90` se puso originalmente solo para detectar descargas completamente vacías (`100 %` ceros de buckets sin firma), pero dejó pasar **25 chips donde el punto caía cerca del borde de la órbita del satélite** (*swath edge*), dejando hasta **68 % del chip en negro (`0`)**. Esos bordes rectos negros meten gradientes artificiales enormes en los parches del ViT.
  2. **¿Por qué no `0.00` exacto?** Porque píxeles aislados de sombra topográfica profunda o agua muy oscura tras corrección atmosférica L2A pueden redondearse a `0` en `int16`, y en zonas costeras/insulares ningún pase cubre el 100 % sin tocar algún píxel enmascarado; `5 %` elimina bordes de órbita reales sin descartar escenas válidas, manteniendo `0.50` como red de seguridad para islas o bordes extremos.

### Decisión 3.5 · ¿Por qué proyectar cada chip a su zona UTM local + margen de 1 píxel + recorte central y no usar `EPSG:4326` o `EPSG:3857`?
- **Elección:** `utm_epsg(lon, lat)` + `half = size * res / 2 + res` + *center-crop*.
- **¿Por qué UTM local y no grados (`EPSG:4326`) o Web-Mercator (`EPSG:3857`)?**
  1. **Clay codifica explícitamente `gsd = 10 m` en su codificación posicional 2D (`posemb_sincos_2d_with_gsd`)**, y ambos modelos fueron pre-entrenados sobre grillas UTM (`MGRS` de Sentinel-2 y tiles HLS están definidos nativamente en **UTM**).
  2. En `EPSG:4326` un píxel en grados se comprime horizontalmente con $\cos\phi$ ($\approx 0.82$ a $35^\circ$), deformando la geometría de copas, parcelas y ríos; en `EPSG:3857` (Web-Mercator) la escala lineal se infla por $\sec\phi$ ($\approx +22\%$ a $35^\circ$), violando el `gsd = 10 m` real. UTM preserva escala métrica casi exacta ($<0.04\%$ de distorsión) y evita doble remuestreo porque coincide con la proyección nativa de los COGs S2/HLS.
  3. **¿Por qué pedir `+ res` (1 píxel extra) y recortar al centro?** Al alinear `bounds_latlon` contra la rejilla entera de píxeles UTM de la escena original, el redondeo de frontera puede devolver `255` o `257` píxeles; pedir 1 píxel extra de margen garantiza matemáticamente $h, w \ge \text{size}$, y el corte central produce siempre tensores exactos `256×256` o `224×224`.

### Decisión 3.6 · ¿Por qué comparar cada modelo en su especificación nativa (`2.56 km @ 10 m, 10 bandas` vs. `6.72 km @ 30 m, 6 bandas`) y no forzar la misma ventana y resolución?
- **Elección:** Usar cada modelo exactamente como dicta su *model card* de pre-entrenamiento.
- **¿Por qué esto y no remuestrear S2 a 30 m / 6 bandas para ambos?**
  1. Si degradáramos Clay a 30 m y 6 bandas, estaríamos midiendo a Clay **fuera de su configuración óptima** (desperdiciando sus 3 bandas *Red-Edge* y su resolución de 10 m); si alimentáramos Prithvi con chips de 10 m (`2.24 km`), violaríamos por un factor $3\times$ la escala física de texturas ($30\text{ m/px}$) con la que aprendió sus filtros de parches $16\times 16$, ya que Prithvi **no** tiene codificación dinámica de `gsd`.
  2. En un contexto de soporte a investigación (*GeoAI core*), la pregunta práctica del usuario es: *"si adopto el flujo recomendado de Clay frente al de Prithvi, ¿qué señal obtengo?"*. Documentar con transparencia que las huellas difieren ($6.55\text{ km}^2$ vs. $45.16\text{ km}^2$) respeta la validez ecológica de cada arquitectura sin introducir artefactos de remuestreo.

---

## 4. Modelos Fundacionales, Preprocesamiento Espectral y Ablaciones

### Decisión 4.1 · ¿Por qué Clay v1.5 y Prithvi-EO-2.0-300M y no un ResNet/ViT de ImageNet, Prithvi-600M o AlphaEarth?
- **Elección:** Clay v1.5 (abierto, Apache-2.0) y Prithvi-EO-2.0-300M (NASA/IBM, Apache-2.0).
- **¿Por qué esto y no las alternativas?**
  1. **Frente a modelos pre-entrenados en fotos RGB (ImageNet / DINOv2):** solo aceptan 3 canales visibles (`R, G, B`). Descartar el borde rojo (*Red-Edge*), el infrarrojo cercano (`NIR`) y el infrarrojo de onda corta (`SWIR`) pierde la estructura foliar y el contenido hídrico de suelos y pastizales, esenciales para ecología terrestre.
  2. **Frente a Prithvi-600M:** en un entorno reproducible **100 % CPU**, el modelo de 300M comparte la misma dimensión latente (`1024-d` en la variante ViT-L) con la mitad de cómputo y memoria.
  3. **Frente a AlphaEarth Foundations (Google DeepMind):** AlphaEarth entrega vectores anuales precalculados de 64-d en Earth Engine (excelente para producción rápida), pero no expone pesos abiertos para auditar internamente tokens de metadatos ni correr ablaciones locales sin dependencia de nube propietaria. Clay y Prithvi son 100 % abiertos e inspeccionables peso por peso.

### Decisión 4.2 · ¿Por qué usar las bandas `B02, B03, B04, B8A, B11, B12` en `hls2-s30` para Prithvi y no `B02..B07` ni `B08`?
- **Elección:** `PRITHVI_BANDS = ["B02", "B03", "B04", "B8A", "B11", "B12"]`.
- **¿Por qué `B8A` (NIR estrecho, 865 nm) y no `B08` (NIR ancho, 842 nm) ni `B05..B07`?**
  1. El producto **HLS** de NASA armoniza Landsat-8/9 OLI (`L30`) con Sentinel-2 MSI (`S30`). El sensor OLI de Landsat mide un canal NIR estrecho ($851\text{–}879\text{ nm}$, banda `B05` en `L30`), cuyo equivalente físico en Sentinel-2 es **`B8A` ($855\text{–}875\text{ nm}$)**, no `B08` (que es ancho y contaminado por absorción de vapor de agua). Asimismo, `SWIR1` y `SWIR2` se llaman `B06, B07` en `L30` pero **`B11, B12` en `S30`**.
  2. Como demostró nuestra auditoría, pedir `B05, B06, B07` a `hls2-s30` inyectaba por error bandas *Red-Edge* ($705\text{–}783\text{ nm}$) en canales normalizados con medias de NIR/SWIR (`2734, 1958, 1363`).

### Decisión 4.3 · ¿Por qué encoders *congelados* (*frozen*) y no *fine-tuning* completo o LoRA?
- **Elección:** Pesos del encoder 100 % congelados (`requires_grad = False`, `eval()`).
- **¿Por qué esto y no ajustar el ViT (*fine-tuning* / LoRA)?**
  1. **Régimen estadístico $p \gg n$:** ajustar 300 millones de parámetros (o incluso ~2–5 M en adaptadores LoRA) con apenas **$n_{\text{train}} \approx 534$ puntos espacialmente autocorrelacionados** memorizaría idiosincrasias regionales de los 4 bloques de entrenamiento y degradaría la transferencia al 5º bloque geográfico.
  2. **Aislamiento causal:** si haces *fine-tuning*, mezclas la calidad de la representación pre-entrenada con tu habilidad para optimizar hiperparámetros de entrenamiento profundo. Congelar el encoder mide sin ambigüedad qué aprendió el pre-entrenamiento auto-supervisado.
  3. **Accesibilidad de hardware:** permite que cualquier investigador reproduzca el flujo entero en una laptop o nodo estándar de CPU sin requerir GPUs A100.

### Decisión 4.4 · ¿Por qué normalizar píxeles con las medias/std del pre-entrenamiento, pero estandarizar embeddings con `StandardScaler` dentro de cada fold?
- **Elección:** Dos normalizaciones distintas con roles opuestos.
- **¿Por qué no normalizar los píxeles con la media/std de nuestros 668 chips?**
  - Porque las capas lineales y `LayerNorm` internas de Clay y Prithvi esperan valores numéricos en el sistema de unidades exacto en que convergieron sus pesos durante millones de iteraciones MAE; cambiar la escala de entrada desplazaría las activaciones a regiones no lineales erróneas.
- **¿Y por qué SÍ ajustar `StandardScaler` a la salida del encoder, pero *dentro* de cada fold del CV?**
  - Porque las 1,024 coordenadas del embedding tienen varianzas heterogéneas en nuestro dominio específico, y la penalización $L_2$ ($\frac{1}{2}\|\boldsymbol{\beta}\|_2^2$) de la regresión logística depende de la escala de cada predictor. Ajustarlo **dentro** de `make_pipeline` en cada fold evita filtrar la media y varianza del bloque geográfico de prueba (*data leakage*).

### Decisión 4.5 · ¿Por qué `clay_nometa` (`time = 0` y `latlon = 0`) y no solo `latlon = 0` (`clay_noll`) ni coordenadas constantes arbitrarias?
- **Elección:** Poner en cero simultáneamente los 4 valores de `time` y los 4 valores de `latlon` (`clay_nometa`).
- **¿Por qué no bastaba poner `latlon = 0` (`clay_noll`)?**
  - Sentinel-2 orbita de forma **heliosíncrona**, cruzando el ecuador siempre cerca de las **10:30 AM hora solar local**. Por tanto, la hora UTC de adquisición obedece $h_{\text{UTC}} \approx 10.5 - \lambda / 15^\circ$. En nuestros 668 puntos medimos empíricamente **$r(\text{lon}, h_{\text{UTC}}) = -0.9905$**, y un clasificador entrenado *únicamente* con los 4 tokens `time` alcanza **0.595 AUC**. Dejar `time` encendido dejaba abierta una puerta trasera directa hacia la longitud y la estacionalidad climática.
- **¿Y por qué `[0, 0, 0, 0]` para ambos en vez de fijar una fecha/ubicación constante arbitraria (p. ej., `lat=0, lon=0, 1 de junio`)?**
  - Al inspeccionar el código fuente de entrenamiento de Clay (`claymodel/datamodule.py`, líneas 81–84), verificamos que durante el pre-entrenamiento **Clay aplica *dropout* conjunto poniendo exactamente `time_tensor.zero_()` y `latlon_tensor.zero_()` en el 20 % de los chips**. Por tanto, `(time=0, latlon=0)` **no** es una entrada fuera de distribución, sino el **modo nativo sin metadatos** para el cual los pesos de Clay fueron explícitamente entrenados (mientras que fijar `lat=0, lon=0` le diría falsamente al modelo que el paisaje está en el Golfo de Guinea).

### Decisión 4.6 · ¿Por qué preferir `emb_mean` (promedio de parches excluyendo CLS) sobre `emb_cls`, aunque reportamos ambos?
- **Elección:** Evaluar ambos en `03_evaluate.py` y adoptar `emb_mean` como representación principal para el explorador y la capa de idoneidad.
- **¿Por qué `emb_mean` y no `emb_cls`?**
  1. Tanto Clay como Prithvi se pre-entrenan con **Masked Autoencoding (MAE)**, cuya función de pérdida reconstruye píxeles a partir de los **tokens espaciales de parche**, sin imponer una pérdida contrastiva o supervisada directa sobre `[CLS]` (a diferencia de CLIP o DINO). En consecuencia, el promedio de parches suele ofrecer representaciones más isótropas para similitud coseno y mayor estabilidad lineal (en Prithvi LogReg: `0.777` en `mean` vs. `0.760` en `cls`; en Clay RF: `0.872` en `nometa_mean` vs. `0.870` en `nometa_cls`).
  2. Además, para caracterizar hábitat ecológico en ventanas de 2.56 km importa la **composición agregada del mosaico de paisaje** (proporción de pastizal, dosel, suelo desnudo, humedad), que el promedio espacial resume de forma directa.

---

## 5. Clasificadores (*Probes*), Líneas Base y Validación Cruzada Espacial

### Decisión 5.1 · ¿Por qué Regresión Logística con penalización $L_2$ (`C = 1.0`) + Random Forest (`300` árboles) y no un MLP profundo, SVM o búsqueda exhaustiva de hiperparámetros?
- **Elección:** `LogisticRegression(C=1.0)` (lineal) + `RandomForestClassifier(300)` (no lineal).
- **¿Por qué esto y no otras familias?**
  1. **Estándar de evaluación de representaciones:** en aprendizaje auto-supervisado (Alain & Bengio, 2016; He et al., 2022), un *linear probe* evalúa si las características semánticas ya son **linealmente separables** en el espacio latente. Si necesitas un MLP de 4 capas encima, no sabes cuánto puso el embedding y cuánto puso el cabezal.
  2. **¿Por qué regularización $L_2$ indispensable?** Con $d = 1024$ predictores y $n_{\text{train}} \approx 534$ observaciones ($d > n$), una regresión logística sin penalización es matemáticamente indeterminada (existe un hiperplano que separa perfectamente cualquier conjunto de entrenamiento con $\boldsymbol{\beta} \to \infty$, colapsando en test). La regularización Ridge ($C = 1.0$) estabiliza el estimador sin requerir un bucle anidado de CV que consumiría grados de libertad con solo 5 bloques espaciales.
  3. **¿Por qué añadir Random Forest como segundo probe?** Como control de no-linealidad e interacciones: permite comprobar si existe señal adicional en combinaciones no lineales de coordenadas del embedding (p. ej., en Prithvi el salto de `0.777` LogReg a `0.839` RF revela que su información está presente pero menos desenredada linealmente que en Clay, donde LogReg `0.857` casi empata con RF `0.872`).

### Decisión 5.2 · ¿Por qué `bioclim quad (ellipsoid)` como línea base climática y no solo lineal ni las 19 variables WorldClim?
- **Elección:** Polinomio de grado 2 (`bio1, rh, bio1², bio1·rh, rh²`) junto al modelo lineal (`bio1, rh`).
- **¿Por qué cuadrático y no lineal?**
  1. Por teoría ecológica fundamental (Hutchinson, 1957; Soberón & Nakamura, 2009), la respuesta fisiológica de una especie a la temperatura y la humedad es **unimodal (forma de campana o elipsoide)**: demasiado frío mata a la garrapata y demasiado calor/sequedad también. Un logit lineal ($\beta_0 + \beta_1 T + \beta_2 H$) solo puede modelar monotonía ("mientras más caliente, mejor"), razón por la cual fallaba como moneda al aire (`AUC = 0.509`).
  2. Incluir términos cuadráticos y cruzados parametriza exactamente una **forma cuadrática / elipsoide en el espacio ambiental** ($\mathbf{x}^\top \mathbf{A} \mathbf{x} + \mathbf{b}^\top \mathbf{x} + c$), que es la misma geometría del paquete `xnicher`, elevando honestamente la línea base a **0.597 AUC** (+0.088).
- **¿Y por qué `bio1 + rh` y no las 19 variables bioclimáticas?** Porque `bio1 + rh` son exactamente las dos covariables seleccionadas fisiológicamente en el estudio publicado de `xnicher` para *R. microplus*; mantenerlas preserva la trazabilidad directa con esa publicación (aunque extender a las 19 variables WorldClim es una extensión natural documentada).

### Decisión 5.3 · ¿Por qué 5 bloques espaciales mediante `KMeans` sobre coordenadas esféricas 3D y no CV aleatorio, grados crudos o bloques con *buffer*?
- **Elección:** `KMeans(n_clusters=5)` sobre $\mathbf{u} = (\cos\phi\cos\lambda,\ \cos\phi\sin\lambda,\ \sin\phi) \in S^2$.
- **¿Por qué NO validación cruzada aleatoria (*random k-fold*)?**
  - Por la primera ley de Tobler y resultados clásicos de Roberts et al. (2017) y Ploton et al. (2020): con CV aleatorio, puntos de entrenamiento y prueba caen a pocos kilómetros entre sí, compartiendo clima, paisaje y sesgo de colecta, lo que infla el AUC pero fracasa al predecir en regiones nuevas.
- **¿Por qué coordenadas 3D en la esfera $S^2$ y no `KMeans` sobre `(lon, lat)` en grados crudos?**
  - A $35^\circ$ de latitud, $1^\circ$ de longitud mide $\cos(35^\circ) \approx 0.82$ veces lo que $1^\circ$ de latitud; agrupar en grados crudos deforma las distancias este-oeste lejos del ecuador. En $S^2 \subset \mathbb{R}^3$, la distancia euclidiana cuerda $2\sin(\theta/2)$ es estrictamente monótona con la distancia geodésica real en cualquier punto del planeta.
- **¿Por qué $k = 5$ clusters adaptativos y no una cuadrícula regular (*checkerboard*) ni $k = 20$?**
  - Con $n = 667$ puntos distribuidos irregularmente sobre tierras emergidas de América, una cuadrícula rectangular deja celdas marinas o casi vacías (con una sola clase, donde ROC-AUC ni siquiera está definido). `KMeans(k=5)` garantiza 5 macrorregiones contiguas con ~133 puntos y ambas clases representadas en todos los folds.
  - **Limitación reconocida frente a *buffered spatial CV*:** en las fronteras entre dos clusters contiguos, pares de puntos cercanos quedan en lados opuestos sin franja de exclusión (*buffer*); añadir un *buffer* calibrado por variograma espacial es el siguiente refinamiento si se busca publicar como artículo ecológico.

### Decisión 5.4 · ¿Por qué ROC-AUC y Average Precision (AP) y no exactitud (*accuracy*), F1 o TSS?
- **Elección:** `roc_auc_score` y `average_precision_score` (libres de umbral).
- **¿Por qué esto y no métricas con umbral como F1, Kappa o TSS (0.5)?**
  - En datos **presencia-background**, la probabilidad posterior predicha $P(y=1 \mid \mathbf{x})$ depende de la razón arbitraria $n_{\text{pres}} : n_{\text{bg}}$ elegida por el analista, **no** de la prevalencia real de la especie en la naturaleza (que es desconocida en datos solo-presencia; Ward et al., 2009). Cualquier umbral fijo como $0.5$ es arbitrario; en cambio, **ROC-AUC** y **AP** evalúan la capacidad de ordenamiento (*ranking*) a lo largo de todos los umbrales posibles.

---

## 6. Interpolación Espacial, Extrapolación y Arquitectura de Producción

### Decisión 6.1 · ¿Por qué similitud coseno ($\hat{\mathbf{E}}\hat{\mathbf{q}}$) + `np.argpartition` y no distancia euclidiana ni un índice aproximado FAISS/HNSW?
- **Elección:** Producto matriz-vector exacto sobre vectores $L_2$-normalizados + `argpartition` en $O(N)$.
- **¿Por qué coseno y no distancia euclidiana sin normalizar?**
  - En espacios de alta dimensión ($d = 1024$) producidos por Transformers con `LayerNorm`, la dirección angular captura la semántica de clases/texturas mientras que pequeñas variaciones de norma pueden reflejar contraste global o brillo residual. Al normalizar $\|\hat{\mathbf{e}}_i\|_2 = 1$, por lo demás, similitud coseno y distancia euclidiana inducen **exactamente el mismo orden de vecinos** ($\|\hat{\mathbf{a}} - \hat{\mathbf{b}}\|_2^2 = 2 - 2\cos(\mathbf{a}, \mathbf{b})$), pero el coseno es interpretable en $[-1, 1]$ y se calcula con una sola llamada BLAS `SGEMV`.
- **¿Por qué búsqueda exacta y no FAISS / HNSW / pgvector?**
  - Porque $9\,783 \times 1024 \times 4\text{ bytes} = \mathbf{38.2\text{ MB}}$. Multiplicar una matriz `float32` de 38 MB por un vector en NumPy/OpenBLAS tarda **$< 1\text{ ms}$** en CPU y devuelve el top-$k$ **100 % exacto**, sin dependencias externas, sin hiperparámetros de recall (`efSearch`) y sin base de datos que mantener. FAISS solo tendría sentido a partir de $\sim 10^6\text{–}10^7$ nodos.

### Decisión 6.2 · ¿Por qué interpolación IDW ($p=2, k=12$) sobre cuerdas esféricas 3D con máscara $3\cdot d_{\text{med}}$ en malla Web-Mercator y no Kriging, TIN o proyección sinusoidal cruda?
- **Elección:** `idw_field` con `cKDTree` en $S^2$, potencia $p=2$, máscara a $3\times$ la mediana entre vecinos y muestreo vertical en `y = arcsinh(tan(lat))`.
- **¿Por qué coordenadas esféricas 3D y no `x = lon * cos(lat)`?**
  - Multiplicar longitud cruda por $\cos(\text{lat})$ sin centrar el meridiano ($\lambda \approx -100^\circ$ en México/EE. UU.) introduce un término parásito $\frac{\partial x}{\partial \phi} = -\lambda\sin\phi \neq 0$, generando una **cizalla diagonal de ~35–40°** respecto a Greenwich que deforma círculos reales en elipses inclinadas. Las cuerdas 3D en $S^2$ tienen distorsión de meridiano exactamente **cero** en cualquier punto del globo y tardan lo mismo en `cKDTree`.
- **¿Por qué IDW ($p=2$) y no Kriging / Procesos Gaussianos?**
  - El servidor calcula un campo nuevo **en cada clic del usuario** sobre 9,783 nodos (~60,000 píxeles de salida). Ajustar un variograma y resolver un sistema de Kriging en cada petición añadiría cientos de milisegundos o segundos de latencia y puede oscilar fuera de $[0, 1]$; IDW es convexo (nunca excede $[\min, \max]$ de los vecinos), determinista y tarda ~40–80 ms en frío (`< 1 ms` en `@lru_cache`).
- **¿Por qué muestrear filas uniformes en `Web-Mercator y` y no uniformes en latitud?**
  - `L.imageOverlay` de Leaflet proyecta la imagen estirándola linealmente sobre el lienzo Web-Mercator (`EPSG:3857`). En un dominio de $70^\circ$ de latitud ($-35^\circ$ a $+35^\circ$), una matriz muestreada linealmente en grados quedaría desplazada decenas de kilómetros respecto a costas y fronteras en latitudes medias.
- **¿Por qué enmascarar celdas a $> 3 \cdot d_{\text{med}}$?**
  - Para **no inventar datos** sobre océanos, grandes lagos o regiones fuera del área accesible $M$: donde no hay soporte muestral cercano, el píxel recibe `alpha = 0` (transparente).

### Decisión 6.3 · ¿Por qué el Índice de Disimilitud y Área de Aplicabilidad (AOA) de Meyer & Pebesma (2021) y no una envolvente convexa o distancia euclidiana sin pesos?
- **Elección:** Distancia al vecino de entrenamiento más cercano en espacio estandarizado ponderado por $|\beta_j|$, calibrada contra el umbral de Tukey entre folds espaciales (`Q75 + 1.5·IQR`).
- **¿Por qué esto y no las alternativas?**
  1. **Frente a una envolvente convexa o MESS univariado:** en $d = 1024$ dimensiones ("maldición de la dimensionalidad"), **casi el 100 %** de cualquier punto nuevo cae fuera del casco convexo de 668 puntos, volviendo inútil la prueba geométrica clásica.
  2. **Frente a distancia euclidiana sin pesos en 1024-d:** cientos de dimensiones del embedding pueden variar por ruido irrelevante para la especie (p. ej., ángulo de calles o brillo de techos) diluyendo las dimensiones que sí usa el clasificador. Ponderar por $|\beta_j|$ mide disimilitud **únicamente en las direcciones del espacio latente que gobiernan la predicción**, y calibrar el umbral con las distancias reales entre folds espaciales conecta directamente el aviso `(outside AOA)` con el régimen donde sabemos que el CV fue validado (`97.7 %` de la malla dentro del AOA).

### Decisión 6.4 · ¿Por qué arquitectura web sin PyTorch en vivo (*precomputed embeddings*) y no inferencia *on-the-fly* sobre cualquier coordenada del planeta?
- **Elección:** Precalcular los 9,783 nodos de $M$ y servir con FastAPI + NumPy/SciPy (~330 MB RAM).
- **¿Por qué esto y no ejecutar Clay en vivo en cada clic?**
  1. Un clic *on-the-fly* requeriría: buscar en STAC (300–800 ms) + leer 10 COGs remotos (1–3 s) + correr un ViT de 300M en CPU (~2.2 s por chip) = **4–6 segundos de espera por clic**, un contenedor de >3 GB RAM con PyTorch y vulnerabilidad a caídas o *rate-limits* externos de Planetary Computer.
  2. Al restringir el explorador a su dominio ecológico real (el área accesible $M$) y precalcular todo, la respuesta baja a **milisegundos**, el servicio cabe en una fracción de GB y nunca falla aunque Planetary Computer esté caído.

---

## 7. Síntesis de Lecciones de Auditoría y Líneas Futuras

La auditoría integral del proyecto dejó cuatro reglas operativas transferibles a cualquier proyecto de GeoAI científico:

1. **Verificar entradas contra la ficha física del sensor, nunca solo contra el código del modelo:** los nombres `B05..B07` de HLS Landsat (`L30`) aplicados a HLS Sentinel (`S30`) producían tensores de forma válida y un AUC engañosamente plausible (`0.82`) alimentando *Red-Edge* donde el modelo esperaba NIR/SWIR.
2. **En satélites heliosíncronos, el reloj UTC es un GPS encubierto:** toda ablación de ubicación que deje activo el token de hora de captura filtra longitud ($r = -0.991$). Las ablaciones deben usar la máscara conjunta entrenada por el propio modelo (`time=0, latlon=0`).
3. **Las líneas base ecológicas deben respetar la geometría de la respuesta biológica:** comparar un ViT de 300 M contra un modelo lineal monótono en variables climáticas exagera artificialmente la ganancia de la IA; exigir un baseline cuadrático/elipsoidal sube el listón de forma justa (`0.509 -> 0.597`).
4. **La geometría esférica importa a escala continental:** aproximaciones planas locales como `x = lon * cos(lat)` sin centrar el meridiano introducen cizallas severas a lo largo de América, mientras que operar sobre la esfera unitaria $S^2 \subset \mathbb{R}^3$ cuesta tres líneas de código y cero distorsión.

---

## Referencias Clave

- Alain, G., & Bengio, Y. (2016). *Understanding intermediate layers using linear classifier probes*. arXiv:1610.01644.
- Barve, N., et al. (2011). The crucial role of the accessible area in ecological niche modeling and species distribution modeling. *Ecological Modelling*, 222(11), 1810–1819.
- He, K., et al. (2022). Masked autoencoders are scalable vision learners. *CVPR*, 16000–16009.
- Meyer, H., & Pebesma, E. (2021). Predicting into unknown space? Estimating the area of applicability of spatial prediction models. *Methods in Ecology and Evolution*, 12(9), 1620–1633.
- Ploton, P., et al. (2020). Spatial validation reveals poor predictive performance of large-scale ecological mapping models. *Nature Communications*, 11, 4540.
- Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8), 913–929.
- Robles Fernández, Á. L., & Jiménez, L. `xnicher`: Virtual species and ecological niche modeling tools in R.
- Soberón, J., & Peterson, A. T. (2005). Interpretation of models of fundamental ecological niches and species' distributional areas. *Biodiversity Informatics*, 2, 1–10.
- Szwarcman, D., et al. (2024). *Prithvi-EO-2.0: A versatile multi-temporal foundation model for Earth observation applications*. NASA / IBM Research.
- Ward, G., Hastie, T., Barry, S., Elith, J., & Leathwick, J. R. (2009). Presence-only data and the EM algorithm. *Biometrics*, 65(2), 554–563.
