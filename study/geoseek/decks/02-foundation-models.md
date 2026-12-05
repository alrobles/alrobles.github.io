# Deck 02 · Foundation models
## ViT, MAE, Clay y Prithvi por dentro

Código: `vendor/prithvi/prithvi_mae.py`, `claymodel` (paquete externo)

<small>Meta: explicar en 2 minutos qué pasa entre "chip" y "vector de 1024 números"</small>

---

## Definición para la entrevista

> A foundation model is a large model **pre-trained with self-supervision** on massive unlabeled data, whose learned representations can be **adapted to many downstream tasks with few labels** — via frozen embeddings, linear probing, or fine-tuning.

Tres ideas: **(1)** sin etiquetas, **(2)** una vez y caro, **(3)** reutilizable y barato.

---

## Paso 1: la imagen se vuelve una secuencia de *tokens*

Un **Vision Transformer (ViT)** no ve píxeles sueltos: corta la imagen en **parches**.

| | Clay v1.5 | Prithvi-EO-2.0-300M |
|---|---|---|
| Chip | 10 × 256 × 256 | 6 × 224 × 224 |
| Parche | 8 × 8 <small>(verificar)</small> | 16 × 16 |
| Nº de parches | 32 × 32 = **1024** | 14 × 14 = **196** |
| Dimensión por token | 1024 | 1024 |

Cada parche (todas sus bandas) → una proyección lineal → **un vector de 1024-d** = un *token*.

Note: Un parche de Clay cubre 80 m × 80 m (8 px × 10 m). Uno de Prithvi, 480 m × 480 m (16 px × 30 m).

---

## Paso 2: ¿dónde está cada parche?

El transformer no sabe el orden de los tokens, así que se le **suman codificaciones**:

- **Posicional**: fila/columna del parche (senos/cosenos), en ambos modelos
- **Clay agrega metadatos** como tokens/encodings:
  - `waves`: longitud de onda de cada banda
  - `gsd`: tamaño de píxel (10 m)
  - `time`: semana del año y **hora** (sin/cos)
  - `latlon`: latitud y longitud (sin/cos)
- **Prithvi-EO-2.0-300M**: `coords_encoding: []` → **no** recibe tiempo ni ubicación

---

## Paso 3: el token CLS

Se agrega al inicio un token especial y aprendible: **[CLS]**.

```
[CLS] [p1] [p2] [p3] ... [p1024]   →   Transformer (24 capas)   →   [CLS'] [p1'] ... [p1024']
```

- Después de pasar por las capas, CLS' "atendió" a todos los parches → **resumen global**
- Alternativa: **promediar** todos los tokens de parche (*mean-pooling*)
- geoseek prueba ambos: `emb_cls` y `emb_mean`

---

## Paso 4: el transformer (en una diapositiva)

Cada una de las 24 capas hace:

1. **Self-attention**: cada token mira a todos los demás y decide cuánto tomar de cada uno
2. **MLP**: transforma cada token por separado
3. Conexiones residuales + LayerNorm

$$\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d}}\right)V$$

Prithvi-300M: 24 capas, 16 *heads*, 1024-d ≈ 300 M parámetros.

Note: No te van a pedir derivar la atención. Sí "what does self-attention buy you over a CNN?". Respuesta: contexto global desde la primera capa; una CNN solo ve un campo receptivo local que crece con la profundidad.

---

## ¿Cómo aprende sin etiquetas? Masked Autoencoder (MAE)

1. Toma una imagen y **oculta ~75 % de los parches**
2. El **encoder** ve solo el 25 % visible
3. Un **decoder** pequeño intenta **reconstruir los píxeles ocultos**
4. Pérdida = error de reconstrucción en los parches ocultos

Para reconstruir un bosque oculto a partir de sus vecinos, el encoder tiene que aprender qué es un bosque, cómo se ve en NIR, cómo cambia con la estación…

**Después del pre-entrenamiento se tira el decoder** y se usa solo el encoder. Eso es lo que geoseek usa.

---

## Clay v1.5 vs Prithvi-EO-2.0

| | Clay v1.5 | Prithvi-EO-2.0-300M |
|---|---|---|
| Quién | Clay Foundation (ONG, abierto) | NASA + IBM |
| Datos de pre-entrenamiento | Multi-sensor (S2, Landsat, NAIP, S1…) | HLS global, ~4 M muestras |
| Truco clave | **Embedding dinámico por longitud de onda** → acepta cualquier sensor | **Temporal**: hasta 4 fechas por muestra |
| Objetivo | MAE (+ pérdida de representación con un *teacher*) <small>(verificar)</small> | MAE |
| Metadatos | tiempo, lat/lon, gsd, λ | ninguno (versión base) |

Note: "Embedding dinámico": en vez de una capa fija por banda, Clay genera los pesos de la proyección a partir de la longitud de onda de cada banda. Por eso un mismo modelo procesa S2 (10 bandas) o NAIP (4 bandas).

---

## Formas de usar un foundation model

| Estrategia | Qué entrenas | Costo | Datos necesarios |
|---|---|---|---|
| **Frozen embeddings + probe** ← geoseek | Solo un clasificador encima | Mínimo (CPU) | Cientos |
| Linear probing | Una capa lineal | Mínimo | Cientos |
| Fine-tuning parcial / LoRA | Algunas capas o adaptadores | GPU | Miles |
| Fine-tuning completo | Todo | GPU, mucho | Miles+ |

**Por qué congelado en geoseek:** 668 puntos frente a 300 M de parámetros → fine-tuning sobreajustaría. Lo congelado aísla "**¿qué sabe ya la representación?**".

---

## Truco de Prithvi en tu código

```python
enc = PrithviViT(img_size=224, patch_size=(1, 16, 16), num_frames=1, ...)
enc_sd = {k.replace("encoder.", ""): v for k, v in sd.items()
          if k.startswith("encoder.") and k != "encoder.pos_embed"}
```

- El checkpoint se entrenó con **4 fechas** (`num_frames=4`); tú usas **1**
- El `pos_embed` guardado es para 4 frames → se descarta y se usa el sin/cos determinista para 1 frame
- `patch_size=(1,16,16)`: el 1 es la dimensión **temporal** (*tubelet*)

---

## Preguntas para responder en voz alta

1. What is a foundation model, and how is it different from a model trained for one task?
2. Explain masked autoencoding in two sentences.
3. Why does Clay take wavelengths as input?
4. CLS token vs mean-pooling: what's the difference?
5. Why frozen embeddings instead of fine-tuning, for 668 points?
6. Name two EO foundation models besides Clay and Prithvi. <small>(AlphaEarth, TerraMind, SatMAE, DOFA, Galileo)</small>
