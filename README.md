# GeoRasterClassify

GeoRasterClassify is an end-to-end, CPU-runnable pipeline for multispectral land-surface
classification on georeferenced aerial and satellite imagery. It queries a tiled raster
archive by bounding box, date, and cloud cover; reads and aligns bands on a common CRS
grid over HTTP (`/vsicurl`), S3, or local disk; builds a ten-channel feature stack from
six reflectance bands plus NDVI, NDWI, NDBI, and BSI; tiles the scenes without leakage;
trains and compares a scikit-learn Random Forest with a small Keras U-Net; and exports a
colour-mapped prediction GeoTIFF plus class polygons that open directly in QGIS. The
five classes are **water**, **vegetation**, **bare earth**, **built-up**, and **haul road**.

## Architecture

| Module | Responsibility |
| --- | --- |
| `georasterclassify/archive.py` | `SceneRef`, STAC/S3/local queries, auto fallback, CRS-aware windowed reads with `rasterio.warp` |
| `georasterclassify/synth.py` | Deterministic 6-band synthetic archive with matching labels and `scenes.json` |
| `georasterclassify/preprocess.py` | Percentile normalisation, NDVI/NDWI/NDBI/BSI, feature stacks, scene-disjoint tiling |
| `georasterclassify/models/rf.py` | Class-balanced per-pixel Random Forest baseline |
| `georasterclassify/models/cnn.py` | 120k-parameter per-pixel U-Net with masked loss and early stopping |
| `georasterclassify/train.py` | Training orchestration, artifact serialisation, `train_log.json` |
| `georasterclassify/evaluate.py` | Accuracy, macro-F1, kappa, per-class report, confusion matrices, figures |
| `georasterclassify/predict.py` | Full-scene inference, GeoTIFF/GeoJSON export, georeferencing checks |
| `georasterclassify/config.py` | Typed `PipelineConfig` loaded from `configs/default.yaml` |
| `georasterclassify/classes.py` | The five-class id/name/colour scheme |
| `georasterclassify/cli.py` | `query`, `prep`, `train`, `evaluate`, and `predict` commands |

```text
STAC / S3 / local scenes.json
        │
        ▼
query_scenes(bbox, date range, cloud %)  ──► outputs/query_report.json
        │
        ▼
read_scene_stack  (reproject / align / mask; 6 bands × H × W)
        │
        ▼
build_feature_stack  (6 percentile-normalised bands + 4 indices = 10 channels)
        │
        ▼
tile_array (64 × 64, invalid fraction ≤ 20 %)  ──► scene-disjoint train/val/test .npz
        │
        ├──────────────► Random Forest (per pixel) ──┐
        │                                            ├──► evaluate ──► metrics.json + figures
        └──────────────► U-Net CNN (per pixel) ──────┘
                                                     │
                                                     ▼
                              predict_scene ──► GeoTIFF + GeoJSON + scene_overview.png
```

**Feature stack (10 channels).** Six bands — B02, B03, B04, B08, B11, B12 — are scaled to
`[0, 1]` using per-scene 2nd/98th percentiles computed only from finite pixels. Four
indices are computed from raw reflectance and clipped to `[-1, 1]`:

```text
NDVI = (B08 - B04) / (B08 + B04)
NDWI = (B03 - B08) / (B03 + B08)
NDBI = (B11 - B08) / (B11 + B08)
BSI  = ((B11 + B04) - (B08 + B02)) / ((B11 + B04) + (B08 + B02))
```

**Scene-disjoint split policy.** All tiles from a scene belong to exactly one split;
overlapping windows never cross the train/val/test boundary. This is stricter than a
random tile split and is recorded in `outputs/dataset_stats.json`.

## How to run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Deterministic labelled archive (6 scenes, 512 × 512, EPSG:32615)
python scripts/make_synthetic_archive.py --out data/archive --n-scenes 6 --size 512

# 2. Individual stages
python -m georasterclassify.cli query    --config configs/default.yaml
python -m georasterclassify.cli prep     --config configs/default.yaml
python -m georasterclassify.cli train    --config configs/default.yaml --model both
python -m georasterclassify.cli evaluate --config configs/default.yaml
python -m georasterclassify.cli predict  --config configs/default.yaml --model best

# Or all six stages in one shot
bash scripts/run_pipeline.sh
```

### Real Sentinel-2 via STAC

`archive_mode: stac` in `configs/default.yaml` queries Earth Search
(`https://earth-search.aws.element84.com/v1`, collection `sentinel-2-l2a`) by bbox,
datetime, and `eo:cloud_cover`, then reads only the requested window through GDAL
`/vsicurl`. The `query` command already does this in `auto` mode; the run below matched
four real scenes. Sentinel-2 L2A COGs do **not** carry land-surface labels, so supervised
commands deliberately fall back to the labelled archive. To train on real imagery, point
`archive_mode: local` (or `s3`) at an archive whose sidecars include a `label` raster.

### S3-compatible archive

```bash
export GRC_ARCHIVE_S3="my-bucket/sentinel-prefix"
# configs/default.yaml: archive_mode: "s3"
```

`search_s3` lists `*.json` sidecars and accepts either an `assets` mapping of band names
to COG keys or an `image` key plus `band_order`. A sidecar needs `id`, `datetime`,
`bbox_wgs84`, `cloud_cover`, `crs`, and optionally `label`, `width`, and `height`.

### Open the prediction in QGIS

Add `outputs/predictions/scene_000_pred.tif` with **Layer → Add Raster Layer**. The
GeoTIFF is EPSG:32615, uint8, nodata 255, and carries the class palette in its colour
table, so QGIS renders the five classes without a manual symbology step. Add
`outputs/predictions/scene_000_pred.geojson` for dissolved class polygons with an
`area_m2` attribute. The prediction covers 512 × 512 pixels at 10 m (26.2144 km²).

## Results

All numbers below were produced by the final `bash scripts/run_pipeline.sh` run in this
build on macOS arm64, Python 3.11.14, CPU-only TensorFlow 2.16.1. The pipeline wall-clock
time was **4 min 37 s**.

**Data mode.** The `query` command reached Earth Search successfully and matched **4 real
Sentinel-2 L2A scenes** (2025-06-02 to 2025-06-27, cloud cover 0.01–11.29%). Because
Sentinel-2 L2A has no land-surface labels, every supervised artifact was produced from
the **deterministic synthetic fallback archive**. `outputs/query_report.json` records
`"source_mode": "stac"` for the query; `outputs/dataset_stats.json` records
`"source_mode": "local_synthetic"` and the fallback reason. In plain terms: **the metrics
below come from the synthetic archive, not from real Sentinel-2 labels.**

| Item | Value |
| --- | --- |
| Labelled scenes | 6 synthetic scenes, 512 × 512 px, 6 bands, 10 m |
| CRS | EPSG:32615 (UTM zone 15N) |
| Train / val / test scenes | 4 / 1 / 1 (scene_002–005 / scene_001 / scene_000) |
| Tiles (64 × 64) | 248 train, 61 val, 64 test — **373 total** |
| Labelled pixels | 1,523,873 |
| Majority-class baseline | 0.3132 accuracy |
| Feature channels | 10 (6 normalised bands + 4 indices) |

Per-class labelled pixel distribution (all splits):

| Class | Pixels | Share |
| --- | ---: | ---: |
| water | 110,959 | 7.28% |
| vegetation | 495,666 | 32.53% |
| bare_earth | 418,932 | 27.49% |
| built_up | 440,824 | 28.93% |
| haul_road | 57,492 | 3.77% |
| **Total** | **1,523,873** | **100%** |

Per-split tile and pixel counts:

| Split | Scenes | Tiles | water | vegetation | bare_earth | built_up | haul_road |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 4 | 248 | 66,103 | 330,675 | 276,578 | 304,853 | 34,358 |
| val | 1 | 61 | 25,056 | 82,875 | 61,160 | 62,351 | 17,720 |
| test | 1 | 64 | 19,800 | 82,116 | 81,194 | 73,620 | 5,414 |

### Headline metrics

| Model | Overall accuracy | Macro-F1 | Cohen's κ | Train time | Model size | Inference (ms/MP) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | **0.9999** | **0.9995** | **0.9999** | 41.935 s | 2.03 MB | 2,736.61 |
| CNN (U-Net) | 0.9986 | 0.9944 | 0.9981 | 156.045 s | 1.60 MB | 1,422.73 |

The CNN has 120,309 parameters, trained for 30 epochs, and stopped without triggering
early stopping. Inference was measured on the 0.262144 MP test split: 0.717 s for RF and
0.373 s for CNN. The majority-class baseline is 0.3132, so both models clear it by a wide
margin.

### Per-class precision / recall / F1 / support

| Class | RF precision | RF recall | RF F1 | CNN precision | CNN recall | CNN F1 | Support |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| water | 1.0000 | 1.0000 | 1.0000 | 0.9994 | 0.9990 | 0.9992 | 19,800 |
| vegetation | 1.0000 | 1.0000 | 1.0000 | 0.9998 | 0.9998 | 0.9998 | 82,116 |
| bare_earth | 1.0000 | 0.9998 | 0.9999 | 0.9990 | 0.9990 | 0.9990 | 81,194 |
| built_up | 0.9999 | 0.9999 | 0.9999 | 0.9991 | 0.9981 | 0.9986 | 73,620 |
| haul_road | 0.9961 | 0.9989 | 0.9975 | 0.9681 | 0.9825 | 0.9752 | 5,414 |

### Top-5 Random Forest features

| Rank | Feature | Importance |
| --- | --- | ---: |
| 1 | B08_norm | 0.1946 |
| 2 | NDWI | 0.1944 |
| 3 | B04_norm | 0.1268 |
| 4 | B02_norm | 0.0978 |
| 5 | B11_norm | 0.0880 |

### Figures

![Random Forest confusion matrix](outputs/figures/confusion_rf.png)
![CNN confusion matrix](outputs/figures/confusion_cnn.png)
![Per-class F1 comparison](outputs/figures/f1_comparison.png)
![Random Forest feature importance](outputs/figures/feature_importance.png)
![RGB, NDVI, and prediction overview](outputs/figures/scene_overview.png)

### Georeferenced output check

The Random Forest prediction for `scene_000` has EPSG:32615, a non-identity transform,
and bounds differences of 0.0 m on all four edges versus the source scene. The GeoJSON
contains five dissolved class polygons whose `area_m2` values sum to the valid raster
area exactly:

| Class | Area (m²) |
| --- | ---: |
| water | 1,980,000 |
| vegetation | 8,211,600 |
| bare_earth | 8,117,700 |
| built_up | 7,362,200 |
| haul_road | 542,900 |
| **Total** | **26,214,400** |

### Interpretation

The Random Forest won on overall accuracy (0.9999 vs 0.9986) and macro-F1 (0.9995 vs
0.9944), although both models are effectively saturated on this synthetic benchmark.
Confusion concentrates on the thin `haul_road` class: the CNN's 95 road errors split
between bare earth (46), built-up (40), and water/vegetation (9), while the RF made only
6 road errors, all into built-up. NDWI is the second most important RF feature (0.1944) behind raw B08 (0.1946),
but the four indices together account for 34.7% of importance versus 65.3% for the raw
bands, so spectral indices did not outperform raw bands overall. The near-perfect scores
reflect separable synthetic signatures and a single held-out scene; they should not be
read as an estimate of real Sentinel-2 accuracy.

A short internship-style findings brief is in [`results/summary.md`](results/summary.md).

## Limitations and next steps

- **Label quality is the dominant limitation.** Synthetic labels are exact by
  construction. Real training needs reference data (CDL, ESA WorldCover, OSM roads, or
  manual polygons), and the five-class scheme must be mapped carefully to those sources.
- **Class imbalance and thin features.** Haul roads are 3.8% of pixels and only a few
  pixels wide; both models lose most of their errors there. Weighted or focal loss,
  targeted oversampling, and morphological post-processing are natural next steps.
- **Per-scene normalisation.** Each scene is stretched independently, which is convenient
  for heterogeneous archives but removes absolute radiometric comparability. Fixed
  training percentiles or surface-reflectance products would be more reproducible.
- **No temporal stacking.** The pipeline treats each date independently; phenology,
  multi-date composites, and cloud/shadow masking (rather than just nodata) are not used.
- **Small model and single test scene.** The CNN is deliberately CPU-friendly and was
  trained on 248 tiles from one synthetic world. A pretrained encoder, augmentation,
  larger tiles, and multi-scene evaluation are needed before operational use.

## Testing and CI

```text
ruff check .   → clean
pytest -q      → 17 passed in 6.62 s (Step 6 run); 4.25 s on the final verification run
```

The suite runs fully offline from a 4-scene, 128-pixel synthetic archive in a temporary
directory. It covers bbox/date/cloud filtering, STAC failure fallback (monkeypatched),
reprojection and nodata preservation, hand-computed NDVI, normalisation bounds, tiling
geometry, scene-disjoint leakage guards, RF/CNN training above the majority baseline, and
GeoTIFF/GeoJSON export checks. GitHub Actions (`.github/workflows/ci.yml`) runs Python
3.11, installs `requirements.txt`, runs `ruff check .`, then `pytest -q`.

## License

MIT — see [LICENSE](LICENSE).
