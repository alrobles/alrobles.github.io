# Deck 01 · Datos
## STAC, Sentinel-2, HLS y chips

Código: `scripts/01_fetch_chips.py` (159 líneas)

<small>Meta: poder escribir sin IA la búsqueda STAC y el recorte de un chip para 1 punto</small>

---

## ¿Qué es STAC?

**S**patio**T**emporal **A**sset **C**atalog: un estándar JSON para describir imágenes satelitales.

| Concepto | Qué es | En geoseek |
|---|---|---|
| **Catalog / API** | El servidor que buscas | Microsoft Planetary Computer |
| **Collection** | Un producto | `sentinel-2-l2a`, `hls2-s30` |
| **Item** | Una escena (un lugar, una fecha) | `S2B_MSIL2A_2024…` |
| **Asset** | Un archivo dentro del item | `B04` → un COG (Cloud-Optimized GeoTIFF) |
| **Properties** | Metadatos que puedes filtrar | `eo:cloud_cover`, `datetime` |

Note: Un COG permite leer solo la ventana que necesitas sin bajar toda la escena. Por eso puedes recortar chips de 2.5 km sin descargar escenas de 100 km.

---

## Sentinel-2 L2A vs HLS

| | Sentinel-2 L2A | HLS S30 (Harmonized Landsat-Sentinel) |
|---|---|---|
| Quién | ESA | NASA |
| Nivel | Reflectancia de superficie (BOA) | Igual, pero **armonizada** con Landsat |
| Resolución | 10/20/60 m | **30 m** (todo re-muestreado) |
| Usado por | **Clay** | **Prithvi** |
| Por qué | Spec de Clay | Prithvi fue pre-entrenado en HLS |

- **L1C** = reflectancia en el tope de la atmósfera; **L2A** = con corrección atmosférica (Sen2Cor)
- **HLS** = misma geometría, BRDF y bandpass ajustados para mezclar Landsat + S2

---

## Bandas de Sentinel-2 (las que usa Clay)

| Banda | Nombre | λ (nm) | Res. |
|---|---|---|---|
| B02 / B03 / B04 | blue / green / red | 490 / 560 / 665 | 10 m |
| B05 / B06 / B07 | red-edge 1–3 | 705 / 740 / 783 | 20 m |
| B08 | NIR (ancho) | 842 | 10 m |
| B8A | NIR estrecho | 865 | 20 m |
| B11 / B12 | SWIR 1 / 2 | 1610 / 2190 | 20 m |

Las de 20 m se re-muestrean a 10 m al apilar (`stackstac`, nearest por defecto).

Note: Red-edge y NIR son sensibles a vegetación (clorofila, estructura). SWIR, a humedad del suelo y vegetación. Para un hábitat de garrapata asociada a potreros, estas bandas son las que más importan.

---

## La conexión

```python
PC = pystac_client.Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1",
    modifier=planetary_computer.sign_inplace,
)
```

- `sign_inplace` agrega un **token SAS** a cada URL de asset → lectura gratuita
- (Hay un cliente E84/AWS definido pero **no se usa**: su bucket es *requester-pays* y devolvía ceros)

<small>Deuda menor: código muerto (`E84`)</small>

---

## La búsqueda: `best_items`

```python
def best_items(catalog, collection, lon, lat, n=3):
    search = catalog.search(
        collections=[collection],
        datetime="2024-01-01/2025-07-01",
        bbox=(lon - 1e-5, lat - 1e-5, lon + 1e-5, lat + 1e-5),
        max_items=50,
        query={"eo:cloud_cover": {"lt": 40.0}},
    )
    items = list(search.items())
    items.sort(key=lambda i: i.properties.get("eo:cloud_cover", 100))
    return items[:n]
```

1. Escenas que **tocan el punto** (bbox minúsculo)
2. En una ventana de 18 meses, con < 40 % de nubes **en toda la escena**
3. Ordena por nubosidad y regresa las 3 mejores

---

## Tres decisiones ocultas en `best_items`

<span class="warn">1. "Menos nubes" no es neutral.</span> En los trópicos, la escena más limpia suele ser de **época seca**. Entonces la fecha de la imagen depende del clima local → sesgo.

<span class="warn">2. `eo:cloud_cover` es de la escena (~110 km), no del chip.</span> Tu chip de 2.5 km puede tener una nube encima aunque la escena tenga 5 %. No hay máscara por píxel (banda SCL).

<span class="warn">3. `max_items=50`:</span> en 18 meses hay ~100+ pasadas; se ordenan solo las primeras 50 que devuelve la API.

Note: Estos tres puntos son material excelente para la pregunta "failure modes that wouldn't show up in metrics".

---

## El recorte: proyección

```python
def utm_epsg(lon, lat):
    zone = int((lon + 180.0) / 6.0) + 1
    return (32700 if lat < 0 else 32600) + zone

def m_to_deg_half(half_m, lat):
    dlat = half_m / 111_320.0
    dlon = half_m / (111_320.0 * math.cos(math.radians(lat)))
    return dlon, dlat
```

- **UTM** = proyección métrica local → píxeles cuadrados de 10 m exactos
- EPSG 326xx = hemisferio norte, 327xx = sur
- 1° de latitud ≈ 111.32 km; 1° de longitud se encoge con `cos(lat)`

---

## El recorte: `chip_from_item`

```python
half = size * res / 2.0 + res          # medio lado + 1 px de margen
bounds = (lon - dlon, lat - dlat, lon + dlon, lat + dlat)
arr = stackstac.stack([item], assets=bands, bounds_latlon=bounds,
                      resolution=res, epsg=epsg, fill_value=0)
chip = arr.compute().values            # [time, band, y, x]
chip = chip.reshape(-1, h, w)          # → [band, y, x]
y0, x0 = (h - size) // 2, (w - size) // 2
return chip[:, y0:y0 + size, x0:x0 + size]   # recorte centrado
```

- `stackstac` lee **solo esa ventana** de cada COG, re-proyecta y apila
- Pide 1 px de más y luego recorta al centro → tamaño exacto garantizado

---

## Tamaños de chip

| Modelo | Bandas | Píxeles | Res. | Ventana |
|---|---|---|---|---|
| Clay | 10 (S2 L2A) | 256 × 256 | 10 m | **2.56 km** |
| Prithvi | 6 (HLS S30) | 224 × 224 | 30 m | **6.72 km** |

<span class="warn">Consecuencia:</span> cada modelo "ve" un área distinta (×7 en superficie). La comparación Clay vs Prithvi no es con entradas idénticas.

---

## Control de calidad y caché

```python
zero_frac = float((chip == 0).mean())
if zero_frac > 0.9:
    continue       # lectura vacía → probar el siguiente item
np.savez_compressed(out_path, pixels=chip.astype(np.int16),
                    item_id=item.id, cloud=..., datetime=..., zero_frac=...)
```

- Si el chip tiene > 90 % ceros, prueba la siguiente escena
- <span class="warn">Pero un chip con 60 % de ceros (borde de escena) pasa</span> → píxeles falsos de 0
- Se guarda el `item_id` → **reproducible** (está en `data/manifest_*.csv`, versionado en git)

---

## Paralelismo y manifiesto

```python
with ThreadPoolExecutor(max_workers=6) as ex:
    futs = {ex.submit(fetch_point, row, model): i for i, row in enumerate(rows)}
    for fut in as_completed(futs):
        pid, status, item_id, cloud = fut.result()
        manifest.append(dict(id=pid, model=model, status=status, ...))
pd.DataFrame(manifest).to_csv(DATA / f"manifest_{model}.csv")
```

- Hilos (no procesos): el trabajo es **I/O de red**, no CPU
- Estados posibles: `ok`, `cached`, `no_item`, `empty_chips`, `error:…`
- Re-ejecutar es seguro: lo que ya existe se salta (`cached`)

---

## <span class="warn">Bug encontrado al estudiar este código</span>

```python
PRITHVI_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07"]   # de hls2-s30
```

| Prithvi espera | HLS **L30** (Landsat) | HLS **S30** (Sentinel) | geoseek pide (S30) |
|---|---|---|---|
| Blue / Green / Red | B02–B04 | B02–B04 | B02–B04 ✔ |
| NIR estrecho | **B05** | **B8A** | B05 = red-edge 1 ✘ |
| SWIR 1 | **B06** | **B11** | B06 = red-edge 2 ✘ |
| SWIR 2 | **B07** | **B12** | B07 = red-edge 3 ✘ |

El `config.json` de Prithvi usa nombres **L30**; se copiaron tal cual a la colección **S30**.

Note: Las medias de normalización del config (2734, 1958, 1363) son de NIR/SWIR, pero se aplican a red-edge. Prithvi sacó 0.82 de AUC con entradas mal formadas: su número real podría ser mayor. Esto entra al deck 06 como prioridad. Es también una historia perfecta de "cómo te puede engañar código generado con IA": corre, no da error y produce números plausibles.

---

## Para practicar (sin IA)

1. Abre un notebook vacío
2. Con `pystac_client` + `planetary_computer`, busca escenas S2 L2A sobre **Lawrence, KS** en junio 2025, < 20 % nubes
3. Imprime `item.id`, `datetime`, `eo:cloud_cover` y la lista de assets
4. Con `stackstac`, recorta un chip de 256 × 256 a 10 m con B04, B03, B02 y grafícalo
5. Bonus: carga también la banda `SCL` y calcula el % de píxeles de nube **en tu chip**

### Preguntas para responder en voz alta
- ¿Por qué UTM y no lat/lon para recortar?
- ¿Qué diferencia hay entre L1C, L2A y HLS?
- ¿Qué sesgo introduce elegir la escena con menos nubes?
