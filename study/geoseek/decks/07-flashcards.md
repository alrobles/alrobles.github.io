# Deck 07 · Flashcards
## Responde en voz alta, en inglés, **antes** de revelar

<small>Presiona → para revelar la respuesta. Si no pudiste contestarla, regresa al deck indicado.</small>

---

### 1 · What does geoseek do, in 30 seconds?

It tests whether **frozen embeddings** from Earth-observation foundation models (Clay v1.5, Prithvi-EO-2.0) carry signal about where a cattle tick occurs. I pull a Sentinel-2/HLS chip per point via STAC, embed it, and evaluate a linear probe under **spatially blocked CV** against a climate baseline. <!-- .element: class="fragment" -->

<small>→ deck 00</small>

---

### 2 · What is STAC and why use it?

A JSON standard for searching satellite imagery (catalog → collection → item → asset). Combined with **Cloud-Optimized GeoTIFFs**, it lets me read only the 2.5 km window I need instead of downloading full scenes. <!-- .element: class="fragment" -->

<small>→ deck 01</small>

---

### 3 · Sentinel-2 L2A vs HLS?

L2A is ESA's atmospherically corrected surface reflectance at 10–60 m. HLS is NASA's product that **harmonizes** Landsat and Sentinel-2 to a common 30 m grid and bandpass. Clay expects S2 L2A; Prithvi was pre-trained on HLS. <!-- .element: class="fragment" -->

<small>→ deck 01</small>

---

### 4 · What's a masked autoencoder?

Hide ~75 % of the image patches, have the encoder see the rest, and train a small decoder to reconstruct the hidden pixels. To do that, the encoder must learn the structure of landscapes. After pre-training, the decoder is discarded and the encoder is reused. <!-- .element: class="fragment" -->

<small>→ deck 02</small>

---

### 5 · CLS token vs mean-pooling?

CLS is a learned token that attends to all patches; mean-pooling averages the patch tokens. In MAE-trained encoders the loss acts on patches, not on CLS, so **mean-pooling is usually as good or better**, as it was in geoseek (Prithvi: 0.82 vs 0.79). <!-- .element: class="fragment" -->

<small>→ deck 03</small>

---

### 6 · Why frozen embeddings and not fine-tuning?

668 labeled points vs ~300 M parameters: fine-tuning would overfit, needs a GPU, and blurs the question. Frozen embeddings + a linear probe are cheap, reproducible on CPU, and isolate **what the representation already knows**. The next step would be linear probing → LoRA if more labels existed. <!-- .element: class="fragment" -->

<small>→ deck 02</small>

---

### 7 · Why spatial CV?

Spatial autocorrelation: nearby points look alike, so random CV leaks near-duplicates into the test set and inflates metrics. Spatial blocks measure **transfer to unseen regions**, which is what a researcher actually needs. Better still: blocks with a buffer sized from the autocorrelation range. <!-- .element: class="fragment" -->

<small>→ deck 04</small>

---

### 8 · Why is the scaler inside the pipeline?

So that its mean and std are fit **only on the training fold**. Fitting preprocessing on all the data before splitting leaks test information. <!-- .element: class="fragment" -->

<small>→ deck 04</small>

---

### 9 · Presence-background vs presence-absence?

Background points sample the available environment; they can contain the species. So the model learns how recorded sites differ from what is available, not where the species is absent, and the maximum achievable AUC is below 1. <!-- .element: class="fragment" -->

<small>→ deck 04</small>

---

### 10 · Your lat/lon ablation: does it prove the signal is imagery?

Not fully. Zeroing sin/cos coordinates gives an **out-of-distribution input**, not a neutral one. And Clay's time token uses the **UTC hour**, which for a sun-synchronous satellite is a proxy for longitude. The clean test is to fix both time and location to a valid constant and re-embed. <!-- .element: class="fragment" -->

<small>→ decks 03, 06</small>

---

### 11 · Why did the lon/lat-only baseline score low?

By construction: under spatial block CV, the test region lies outside the training coordinate range, so a coordinate model cannot extrapolate. It's a weak control for location leakage. <!-- .element: class="fragment" -->

<small>→ deck 04</small>

---

### 12 · Why did bioclim score near 0.5?

Because it was a **linear** logistic model on 2 variables, and niches are hump-shaped. A quadratic (ellipsoidal) model, which is what xnicher fits, is the fair baseline. <!-- .element: class="fragment" -->

<small>→ decks 04, 06</small>

---

### 13 · Tell me about a bug metrics didn't catch.

Prithvi's config names bands with HLS-**L30** codes; I requested them from the **S30** collection, where B05–B07 are red-edge, not NIR/SWIR. The pipeline ran and gave a plausible 0.82 AUC. I caught it by checking inputs against the model card. <!-- .element: class="fragment" -->

<small>→ decks 01, 06</small>

---

### 14 · How does the demo answer queries without the model?

All embeddings are precomputed and L2-normalized once at startup. A query is one matrix-vector product, so the cosine similarity against 9,783 nodes takes about a millisecond. Then `argpartition` gets the top-k, and IDW turns node values into a raster. <!-- .element: class="fragment" -->

<small>→ deck 05</small>

---

### 15 · Why isn't the suitability layer an SDM?

It's a probe score trained on presence-background with a 1:1 ratio, it has no area-of-applicability mask (so it extrapolates silently), and it hasn't been validated against independent presence-absence data. I label it an "embedding-signal surface." <!-- .element: class="fragment" -->

<small>→ deck 05</small>

---

### 16 · What would you do next with geoseek?

Fix the Prithvi bands, run the time-leak test, use a quadratic climate baseline, add buffered spatial CV and an area-of-applicability mask, then compare against AlphaEarth's precomputed embeddings, which would remove the whole fetch-and-embed step. <!-- .element: class="fragment" -->

<small>→ deck 06</small>

---

### 17 · How did you use AI building this, and how do you check it?

I used AI agents to move fast on the plumbing: STAC, model loading, the web demo. Then I audited every step myself: inputs against model cards, ablations, baselines, and a line-by-line review. That audit found real bugs. **AI for speed, my own review for trust.** <!-- .element: class="fragment" -->

<small>→ deck 06</small>
