# GeoDuels GeoAI

This is a local, open-imagery data pipeline for a country-level screenshot classifier. It deliberately does **not** collect, cache, or train on Google Street View imagery. Google/GeoGuessr screenshots may be passed to the local prediction command for personal evaluation, but must not be systematically captured or added to the training dataset.

## Setup

```bash
cd /home/jeppe/Documents/Kod/geoguessr-ai
python3 -m venv .venv
. .venv/bin/activate
pip install -e '.[train,test]'
pytest
```

All downloaded images, boundary files, manifests, and checkpoints belong below `data` or `artifacts`; both are ignored by Git. Keep the Mapillary token in your shell environment, never a tracked file:

```bash
export MAPILLARY_ACCESS_TOKEN='...'
```

## Build a dataset

Collect one bounded area at a time. `bbox` is `min_lon,min_lat,max_lon,max_lat`.

```bash
geoai collect-mapillary \
  --bbox 17.6,59.1,18.3,59.5 --max-images 2000 \
  --output data/stockholm.raw.jsonl
```

Download a country-boundary GeoJSON with an `ISO_A2` property (for example, Natural Earth Admin 0 Countries) into `data/countries.geojson`, then label without a reverse-geocoding API:

```bash
geoai label-countries \
  --input data/stockholm.raw.jsonl --boundaries data/countries.geojson \
  --output data/stockholm.labelled.jsonl
geoai download \
  --input data/stockholm.labelled.jsonl --images-dir data/images \
  --output data/stockholm.downloaded.jsonl
geoai curate \
  --input data/stockholm.downloaded.jsonl --output data/stockholm.curated.jsonl \
  --min-distance-metres 75 --max-per-country 2000
```

Repeat collection across geographically diverse areas, concatenate the curated JSONL files, and use only the final manifest for model work. The curation command removes nearby frames in the same sequence, removes visual near-duplicates, balances country counts, and assigns deterministic 0.25-degree spatial train/validation/test cells.

Every manifest record retains source, image ID, URL, author, licence, exact latitude/longitude, country, optional source-region label, sequence, and timestamp. Retain that manifest with any exported dataset so attribution and removals remain traceable. The Nordic pipeline writes region labels such as `stockholm`, `oslo`, and `helsinki`, ready for a future city/region classifier or coordinate-retrieval model.

## Train and predict

The baseline is a pretrained ResNet-18 country classifier. It uses complete frames letterboxed to 320×320 rather than a centre crop. It is intended as a cheap baseline; replace it with a CLIP/DINOv2 encoder only after measuring the baseline on the spatial test split and a separately maintained private screenshot benchmark.

```bash
python -m geoai.train \
  --manifest data/world.curated.jsonl --output artifacts/country-resnet18.pt --epochs 10
python -m geoai.predict \
  --checkpoint artifacts/country-resnet18.pt --image /path/to/screenshot.png --top-k 5
python -m geoai.evaluate \
  --checkpoint artifacts/country-resnet18.pt --manifest data/world.curated.jsonl \
  --split test --output artifacts/spatial-test-report.json
python -m geoai.explain \
  --checkpoint artifacts/country-resnet18.pt --image /path/to/screenshot.png \
  --output artifacts/screenshot-gradcam.jpg --actual-country SE --panel-size 640 --device cpu
```

The prediction command reads only a local file and performs no upload. It returns country ISO codes and confidence scores. The evaluation command reports held-out spatial top-1/top-5 accuracy, per-country top-1 accuracy, and expected calibration error. The explanation command writes a large panel with the source image, exact model crop, Grad-CAM overlay, and top-3 confidence bars. It visualises influential pixels, not verified model reasoning.

Collection checkpoints are resumable: selected vector-tile IDs are saved before metadata fetching, successfully hydrated rows are appended immediately, and the training script reuses any completed `*.curated.jsonl` region.

For city-sized collection regions, the runner re-splits the combined manifest with 0.05-degree spatial cells before training. This preserves separate train, validation, and test coverage in every country without downloading data again.

## Nordic model and logout-safe daemon

`scripts/start_nordic_training.sh` builds a separate Finland/Sweden/Norway/Denmark model from 16 region samples defined in `configs/nordic-regions.tsv`. Its checkpoints and datasets are separate from the starter model, and it resumes any completed region after interruption.

Mapillary tile, metadata, and thumbnail failures are retried; tiles/images that remain unavailable are skipped and reported so one transient API error does not abort the whole run.

To run it interactively:

```bash
export MAPILLARY_ACCESS_TOKEN='your-private-token'
DEVICE=cuda NORDIC_IMAGES_PER_REGION=1000 NORDIC_EPOCHS=15 \
  bash scripts/start_nordic_training.sh
```

To keep it running after logout, install the user service, place the private token in the generated user-only environment file, enable user lingering, then start the unit:

```bash
bash scripts/install_nordic_daemon.sh
nano ~/.config/geoguessr-ai/nordic.env
loginctl enable-linger "$USER"
systemctl --user enable --now geoguessr-ai-nordic.service
```

Monitor it with `journalctl --user -u geoguessr-ai-nordic.service -f`; stop it with `systemctl --user stop geoguessr-ai-nordic.service`.

### Coordinate model

The Nordic manifest already contains every image's GPS target, so coordinate training reuses downloaded data and needs no Mapillary collection. It predicts a latitude/longitude point through a 3D Earth-vector regression head and reports kilometre error on the held-out test split:

```bash
DEVICE=cuda COORD_EPOCHS=15 bash scripts/train_nordic_coordinates.sh
python -m geoai.predict_coordinates \
  --checkpoint artifacts/nordic/nordic-coordinate-resnet18.pt --image /path/to/image.jpg --device cuda
```

With the current city-focused Nordic data, treat coordinate predictions as approximate regional estimates; a future image-retrieval model will be better for street-level precision.

### Spherical flow model and uncertainty

The spherical flow model is a separate probabilistic coordinate model; it does not replace or change the deterministic coordinate-vector model or its checkpoints. It learns an image-conditioned tangent vector field on the unit sphere with conditional Riemannian flow matching. Training paths run from uniform spherical noise at `s=0` to the true GPS unit vector at `s=1`, and prediction follows that field with exponential-map steps that stay on the sphere.

```bash
python -m geoai.train_spherical_flow \
  --manifest data/world.curated.jsonl \
  --output artifacts/spherical-flow-resnet18.pt \
  --epochs 15 --batch-size 32 --device cuda
python -m geoai.predict_spherical_flow \
  --checkpoint artifacts/spherical-flow-resnet18.pt \
  --image /path/to/image.jpg --samples 64 --steps 80 \
  --guidance-scale 1.0 --seed 7 --device cuda
python -m geoai.predict_spherical_flow \
  --checkpoint artifacts/spherical-flow-resnet18.pt \
  --image /path/to/image.jpg --format json --include-samples
python -m geoai.evaluate_spherical_flow \
  --checkpoint artifacts/spherical-flow-resnet18.pt \
  --manifest data/world.curated.jsonl --split test \
  --samples 64 --steps 80 \
  --output artifacts/spherical-flow-test-report.json --device cuda
```

`--samples` is the number of generated coordinate hypotheses. More samples describe the learned distribution more densely but require more flow evaluations. `--steps` controls the exponential-Euler integration resolution and defaults to 80. `--guidance-scale 1.0` is the ordinary image-conditional model; `0.0` is unconditional, and other values apply classifier-free guidance using `v_uncond + scale * (v_cond - v_uncond)`.

The default point estimate is the **spherical medoid**: the generated sample with the smallest total great-circle distance to all other samples. It remains a valid generated mode even when normalized averaging would fall between distant modes. Prediction reports median and p90 sample radii around that medoid. Evaluation also reports the spherical energy score in kilometres,

```text
E[d(X, y)] - 0.5 E[d(X, X')],
```

which assesses both sample accuracy and spread. These generated samples can represent asymmetric or multimodal uncertainty; they are not Gaussian latitude/longitude error bars, likelihoods, or NLL estimates.

For the Nordic pipeline, run `bash scripts/train_nordic_spherical_flow.sh`. Its epochs, batch size, workers, validation/evaluation samples, integration steps, device, manifest, and output directory are configurable with `SPHERICAL_FLOW_EPOCHS`, `SPHERICAL_FLOW_BATCH_SIZE`, `SPHERICAL_FLOW_WORKERS`, `SPHERICAL_FLOW_SAMPLES`, `SPHERICAL_FLOW_STEPS`, `DEVICE`, `NORDIC_SPHERICAL_FLOW_MANIFEST`, and `SPHERICAL_FLOW_ARTIFACT_DIR`.

**Data limitation:** small, city-focused Nordic training data cannot support reliable global uncertainty estimates. Samples from such a checkpoint describe only what that restricted dataset taught the model and must not be interpreted as globally calibrated coverage.

The approach is conceptually informed by *Around the World in 80 Timesteps: A Generative Approach to Global Visual Geolocation*. The implementation here is native to this repository and uses its existing coordinate convention, manifests, transforms, and PyTorch CLI style.

### Interactive flow visualizer

Run the local visualizer from the repository root, then open `http://127.0.0.1:8765`:

```bash
python -m geoai.visualize_spherical_flow --device cuda --open-browser
```

The checkpoint picker scans the repository for `.pt` and `.pth` files and accepts any path under `--root`. Standard spherical-flow checkpoints and flow arms from the encoder comparison use the same loader and image transform as prediction. C-RADIO checkpoints still require their pinned base model to be present in the local cache.

After an image is uploaded, the tool records every exponential-Euler integration state and displays the actual image-conditioned tangent vector field on a draggable S2 view at the selected flow time. Viridis sphere color encodes field magnitude. Gray, view-adaptive streamlines show field topology, while persistent gray particles move in the field direction at a magnitude-dependent speed. Particle positions and short histories survive step changes, so changing the timeline changes their velocity rather than respawning them. Particle animation continues at the selected step even when the flow-matching timeline is paused. Drag the sphere to rotate it, use the mouse wheel to zoom, or play and scrub the timeline.

The visualizer supports up to 65,536 test particles and evaluates large ensembles in bounded batches. Integration, spherical covariance contours, and uncertainty radii use every particle. Untraced particles are represented by the 1σ, 2σ, and 3σ contour lines rather than individual markers. Above 2,048 particles, the endpoint medoid is selected from 1,024 evenly spaced generated candidates while its distance cost is evaluated against the full ensemble.

The sigma lines are tangent-covariance ellipses mapped back onto S2. They are omitted while the directional mean is statistically indistinguishable from uniform noise at the 1% level. After the mean becomes defined, each contour appears independently once its radius is inside the spherical log map's unique region, so 2σ and 3σ may appear later than 1σ.

`Traced particles` controls how many complete paths are drawn and can range from 1 through the total test-particle count. Trace 1 is always the orange medoid trajectory. Additional trajectories are selected deterministically from the full ensemble using the sampling seed and are drawn with gray paths and gray current-position dots. Selecting all test particles traces the complete ensemble and can substantially increase response size and browser rendering time.

The server binds to localhost by default and only loads checkpoints inside `--root`. Checkpoints are deserialized with the repository's existing PyTorch loader, so point `--root` only at trusted local files.

### Expanded Nordic daemon

The larger Nordic run adds 25 geographically distributed regions, repairs the
Norway `-99` country label using the configured collection country, rebuilds the
dataset, and trains new country and coordinate models in `artifacts/nordic-expanded`.
From a terminal where `MAPILLARY_ACCESS_TOKEN` is already exported, install and
start its logout-safe user service with:

```bash
bash scripts/install_nordic_expansion_daemon.sh
```

The installer writes the token only to
`~/.config/geoguessr-ai/nordic-expansion.env` with owner-only permissions.
Monitor it with:

```bash
journalctl --user -fu geoguessr-ai-nordic-expansion.service
```

### One-command starter run

The script automatically downloads Natural Earth's public-domain country boundaries if needed, discovers candidates through Mapillary's zoom-14 vector tiles, then uses small per-image Graph requests only for selected thumbnail metadata. This avoids unreliable dense bbox image searches. The starter run currently trains on Stockholm, Berlin, and Tokyo. It needs a Mapillary token in your terminal, never in the script:

```bash
export MAPILLARY_ACCESS_TOKEN='MLY|...'
bash scripts/start_training.sh
```

Use `DEVICE=cuda` on a CUDA-capable machine, or adjust the collection/training size with `IMAGES_PER_REGION=2000 EPOCHS=10`. The runner waits 0.25 seconds between vector-tile and metadata requests, retries timeouts four times, and uses a 60-second read timeout; override those with `MAPILLARY_PAUSE_SECONDS` and `MAPILLARY_TIMEOUT_SECONDS` if needed.

## Data/usage guardrails

- Use Mapillary only through its documented API and comply with its current terms and CC-BY-SA attribution obligations.
- Check each Panoramax instance's advertised licence before adding it; use the same manifest fields as Mapillary.
- Do not scrape, mass-download, store, or create training data from Google Maps/Street View.
- Treat the Google/GeoGuessr screenshot benchmark as evaluation-only unless you have explicit rights to use images for training.
