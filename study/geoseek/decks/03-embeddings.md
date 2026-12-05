# Deck 03 · Embeddings
## El forward pass, línea por línea

Código: `scripts/02_embed.py` (172 líneas)

<small>Meta: reescribir a mano el forward de Clay para 1 chip</small>

---

## Qué produce este script

```
results/embeddings_<tag>.npz
  ids      (N,)        id del punto
  emb_cls  (N, 1024)   token CLS de la última capa
  emb_mean (N, 1024)   promedio de los tokens de parche
```

Tags: `clay`, `clay_noll` (lat/lon en cero), `prithvi`

Todo en **CPU**, sin gradientes (`torch.no_grad()`), modelo congelado.

---

## Paso 1: normalización por banda (Clay)

```python
meta = yaml.safe_load(open("vendor/clay/metadata.yaml"))
s2 = meta["sentinel-2-l2a"]
mean = torch.tensor([s2["bands"]["mean"][b] for b in order])
std  = torch.tensor([s2["bands"]["std"][b]  for b in order])
...
pxs.append((px - mean[:, None, None]) / std[:, None, None])
```

- **z-score por banda** con las estadísticas **del pre-entrenamiento**, no de tus datos
- `[:, None, None]` = broadcasting: (10,) → (10, 1, 1) para restar a (10, 256, 256)
- Si las estadísticas no corresponden a tus píxeles, el modelo ve una imagen "rara"

Note: Pregunta para investigar: desde 2022 (processing baseline 04.00) los productos S2 L2A traen un offset de +1000 en el DN. ¿Las medias de Clay (blue = 1105) asumen ese offset o no? Es un detalle de "domain knowledge" que impresiona si lo traes resuelto.

---

## Paso 2: metadatos de Clay

```python
def clay_time_latlon(dt_str, lat, lon):
    d = datetime.fromisoformat(dt_str.replace("Z", "+00:00"))
    week = d.isocalendar().week * 2 * math.pi / 52
    hour = d.hour * 2 * math.pi / 24
    la, lo = math.radians(lat), math.radians(lon)
    time4   = [sin(week), cos(week), sin(hour), cos(hour)]
    latlon4 = [sin(la), cos(la), sin(lo), cos(lo)]
    return time4, latlon4
```

- **¿Por qué sin/cos?** La semana 52 y la 1 están juntas: el círculo preserva la continuidad
- `zero_latlon=True` → `latlon4 = [0, 0, 0, 0]`

---

## <span class="warn">Dos problemas en la diapositiva anterior</span>

**1. La hora está en UTC.** Sentinel-2 es heliosíncrono: pasa a las ~10:30 **hora solar local**.
$$\text{hora UTC} \approx 10.5 - \frac{\text{lon}}{15}$$
→ el token `time` **codifica la longitud**, aunque lat/lon estén en cero.

**2. `[0,0,0,0]` no es "sin información".** sin² + cos² = 1 siempre; el vector cero **no existe** en el círculo. Es una entrada fuera de distribución, no una entrada neutral.

Note: Ese es el hallazgo más valioso para la entrevista. La ablación "clay_noll" probó "coordenadas basura", no "sin coordenadas", y dejó abierta una puerta por el tiempo.

---

## Paso 3: el datacube y el forward

```python
cube = {"pixels": torch.stack(pxs),            # (B, 10, 256, 256)
        "time":   torch.tensor(times),          # (B, 4)
        "latlon": torch.tensor(latlons),        # (B, 4)
        "waves":  waves,                        # (10,)  longitudes de onda
        "gsd":    gsd}                          # (1,)   10 m
with torch.no_grad():
    patches, _ = enc.to_patch_embed(cube["pixels"], cube["waves"])
    patches = enc.add_encodings(patches, cube["time"], cube["latlon"], cube["gsd"])
    cls_t = enc.cls_token.expand(B, -1, -1)
    tokens = enc.transformer(torch.cat((cls_t, patches), dim=1))
```

| Línea | Qué pasa | Forma |
|---|---|---|
| `to_patch_embed` | parches → tokens, pesos generados desde `waves` | (B, 1024, 1024) |
| `add_encodings` | + posición (escalada por gsd) + tiempo + lat/lon | igual |
| `cat(cls, …)` | antepone CLS | (B, 1025, 1024) |
| `transformer` | 24 capas de atención | (B, 1025, 1024) |

---

## Paso 4: extraer los vectores

```python
cls_out.extend(tokens[:, 0].numpy())            # token 0 = CLS
mean_out.extend(tokens[:, 1:].mean(1).numpy())  # promedio de los 1024 parches
```

- `tokens[:, 0]` → (B, 1024)
- `tokens[:, 1:].mean(1)` → promedio sobre la dimensión de tokens → (B, 1024)

<small>Deuda: el docstring dice "clay: all tokens incl. cls", pero el código **excluye** el CLS. El código es lo que cuenta; corrige el comentario.</small>

Note: Nota que el script llama a las piezas internas del encoder (`to_patch_embed`, `add_encodings`, `transformer`) en vez de usar la API pública del `Embedder`. Eso evita el enmascaramiento del MAE, pero ata tu código a la estructura interna de esa versión de claymodel (fijada por commit en requirements.txt).

---

## CLS vs mean-pool: ¿cuál usar?

| | CLS | Mean-pool |
|---|---|---|
| Qué es | Un token entrenado para resumir | Promedio de todos los parches |
| A favor | Puede ponderar lo importante | Robusto, captura la composición del paisaje |
| En contra | En MAE puro, el CLS no recibe señal directa de la pérdida | Diluye objetos pequeños |
| Resultado geoseek | 0.852 (Clay) / 0.785 (Prithvi) | **0.853** / **0.818** |

En modelos MAE, **mean-pool suele ser mejor o igual** porque la pérdida actúa sobre los parches, no sobre el CLS.

---

## Prithvi: el mismo esquema, más simple

```python
px = (px - mean[:, None, None]) / std[:, None, None]
feats = enc.forward_features(px.unsqueeze(0))   # lista de salidas por capa
x = feats[-1][0]                                 # última capa, primer (único) batch
cls_out.append(x[0].numpy())                     # CLS
mean_out.append(x[1:].mean(0).numpy())           # mean de 196 parches
```

- Sin metadatos (no hay tiempo ni lat/lon)
- Un chip a la vez (sin *batching*) → más lento
- <span class="warn">Recuerda: los canales 4–6 son red-edge, no NIR/SWIR (deck 01)</span>

---

## Detalles de ingeniería que debes saber explicar

- `torch.set_num_threads(EMB_THREADS)`: controla los hilos de CPU (por defecto 4)
- `weights_only=True` en `torch.load`: carga solo tensores, no código pickle arbitrario → **seguridad**
- `strict=False` en `load_state_dict`: tolera llaves faltantes (el `pos_embed` que se descartó). Se imprime cuántas faltan: <span class="warn">hay que verificar que sea solo esa</span>
- `enc.eval()` + `requires_grad=False`: desactiva dropout y gradientes

---

## Ejercicio (sin IA)

1. Carga **un** chip de `data/chips/clay/<id>.npz`
2. Imprime `pixels.shape`, `pixels.dtype`, min/max por banda, `datetime`
3. Normaliza con las medias/std de `metadata.yaml`: ¿quedan cerca de media 0 y std 1?
4. Calcula a mano `hour` UTC y comprueba: ¿hora ≈ 10.5 − lon/15?
5. Para 50 puntos, grafica `hour` UTC vs `lon`. Si es una línea, encontraste la fuga.

### Preguntas en voz alta
- Why encode time with sin/cos?
- Why is zeroing lat/lon not a clean ablation?
- Why mean-pool over CLS for a MAE-trained encoder?
