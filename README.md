# GeoRasterClassify

GeoRasterClassify is an end-to-end, CPU-runnable pipeline for land-surface classification on
georeferenced satellite imagery. It queries a raster archive by bounding box, date and cloud
cover, builds a ten-channel feature stack, compares a Random Forest with a small U-Net, and
exports a GeoTIFF and class polygons that open directly in QGIS.

Everything runs on a CPU; the results below were produced on an 8-core laptop.

## Results

### Real Sentinel-2 imagery

36 blocks of 512 × 512 pixels at 10 m from one Sentinel-2 pass over Las Vegas and Lake Mead
(2021-09-07), labelled with the ESA WorldCover 2021 map. Each model was trained and tested on
five different block splits, chosen before any result was seen.

| Mean over 5 splits (lowest to highest) | Accuracy | Macro-F1 | Cohen's κ |
| --- | ---: | ---: | ---: |
| Always the most common class | 0.650 (0.593–0.697) | | |
| Random Forest | 0.681 (0.624–0.739) | 0.557 (0.476–0.681) | 0.478 (0.435–0.552) |
| CNN (U-Net) | **0.864** (0.822–0.928) | **0.626** (0.516–0.787) | **0.697** (0.537–0.839) |

The CNN is clearly better on real data. The Random Forest barely beats always guessing bare
earth.

| Class (test pixels of all splits together) | RF precision | RF recall | CNN precision | CNN recall | Pixels |
| --- | ---: | ---: | ---: | ---: | ---: |
| water | 0.938 | 0.961 | 0.976 | 0.970 | 422,514 |
| vegetation | 0.230 | 0.519 | 0.650 | **0.096** | 885,529 |
| bare earth | 0.905 | 0.610 | 0.849 | 0.979 | 5,569,986 |
| built-up | 0.660 | 0.927 | 0.913 | 0.862 | 1,697,807 |

WorldCover has no haul-road class, so real data has four classes.

### Synthetic against real

| Trained on | Tested on | RF accuracy | RF macro-F1 | CNN accuracy | CNN macro-F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| synthetic | synthetic | 0.9999 | 0.9995 | 0.9986 | 0.9944 |
| real | real | 0.681 | 0.557 | 0.864 | 0.626 |
| synthetic | real | 0.291 | 0.239 | 0.218 | 0.209 |

The synthetic score says nothing about real accuracy, and it picks the wrong model. Models
trained on the synthetic scenes do worse on real imagery than guessing the most common class.

### Where the errors come from

| Source | Random Forest | CNN |
| --- | ---: | ---: |
| **Class confusion:** share of vegetation pixels called bare earth | 35% | 85% |
| **Mixed pixels:** accuracy inside patches / at class edges | 0.713 / 0.525 | 0.920 / 0.593 |
| **Labels:** accuracy where the 2020 and 2021 maps agree / disagree | 0.700 / 0.527 | 0.894 / 0.617 |
| **Clouds:** accuracy on cloud-covered pixels, cloudy date / same pixels, clear date | 0.126 / 0.671 | 0.762 / 0.912 |

- **Desert vegetation is the main weakness.** Sparse shrub and bare ground look alike at 10 m,
  and the map draws a hard line between them. The CNN mostly gives up on the class.
- **Label noise is part of the error.** WorldCover is itself a model product, not a ground
  survey. The two yearly editions disagree on 11% of the test pixels. Even where they agree
  and away from class edges, accuracy is 0.722 (RF) and 0.930 (CNN).
- **Per-scene normalisation hurts the Random Forest.** Each block is stretched to its own
  2nd/98th percentiles, so the same surface gets different values in different blocks. With
  plain reflectance the forest reaches 0.756 accuracy and 0.636 macro-F1. The default is
  unchanged.

All numbers are in [`outputs/real/summary.json`](outputs/real/summary.json), with one file per
split next to it.

### Synthetic benchmark

Six generated scenes (4 train, 1 validation, 1 test), five classes, majority baseline 0.3132.

| Model | Accuracy | Macro-F1 | Cohen's κ | Haul-road F1 | Train time | Model size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 0.9999 | 0.9995 | 0.9999 | 0.9975 | 41.9 s | 2.03 MB |
| CNN (U-Net, 120,309 parameters) | 0.9986 | 0.9944 | 0.9981 | 0.9752 | 156.0 s | 1.60 MB |

The exported GeoTIFF matches its source scene's bounds exactly, and the polygon areas add up to
the raster area. Full report: [`outputs/metrics.json`](outputs/metrics.json).

![RGB, NDVI, and prediction overview of a synthetic scene](outputs/figures/scene_overview.png)

### What is validated and what is not

- **Validated:** the query, read, tiling, training and scoring path on real Sentinel-2 imagery,
  on blocks the models never saw, over five splits.
- **Not validated:** other regions, seasons or sensors, accuracy against ground truth instead of
  WorldCover, and haul roads on real imagery.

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
| `scripts/make_real_archive.py` | Sentinel-2 scenes and ESA WorldCover labels, cut into separated blocks |
| `scripts/evaluate_real.py` | Five block-disjoint splits on real data and the error breakdown |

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

**Splits.** All tiles from a scene or block belong to exactly one split. The real blocks are
also at least one block (5.12 km) apart.

## How to run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Synthetic benchmark: generate, query, prep, train, evaluate, predict
bash scripts/run_pipeline.sh

# Real data: 150 MB per archive, no account needed
python scripts/make_real_archive.py --out data/real
python scripts/make_real_archive.py --out data/real_2020 --label-year 2020
python scripts/make_real_archive.py --out data/real_cloudy --dates 2021-08-18 2021-08-18

for seed in 42 43 44 45 46; do python scripts/evaluate_real.py run --seed $seed; done
python scripts/evaluate_real.py summary

ruff check . && pytest -q
```

Each stage is also a command: `python -m georasterclassify.cli query|prep|train|evaluate|predict
--config configs/default.yaml`. `archive_mode` in the config chooses STAC, S3 or a local archive.
STAC scenes have no labels, so training needs an archive with a `label` raster, which is what
`make_real_archive.py` builds.

### S3-compatible archive

```bash
export GRC_ARCHIVE_S3="my-bucket/sentinel-prefix"
# configs/default.yaml: archive_mode: "s3"
```

`search_s3` lists `*.json` sidecars and accepts either an `assets` mapping of band names
to COG keys or an `image` key plus `band_order`. A sidecar needs `id`, `datetime`,
`bbox_wgs84`, `cloud_cover`, `crs`, and optionally `label`, `width`, and `height`.

## Limitations

- One region, one date and one sensor. The desert makes vegetation unusually hard.
- The share of built-up land differs a lot between test splits, so macro-F1 moves a lot too.
- Scores measure agreement with WorldCover, not with the ground.
- No multi-date stacking and no pretrained encoder.

## What I learned

- **A near-perfect synthetic score told me nothing.** Both models scored above 0.998 on synthetic scenes. On real imagery the
  CNN got 0.864 and the Random Forest 0.681.
- **Synthetic data can pick the wrong model.** The Random Forest won there and lost clearly on real data.
- **I always need a simple baseline.** Guessing the most common class already gets 0.650, so the Random Forest's 0.681 is barely
  an improvement.
- **Accuracy hides rare classes.** The CNN has the better accuracy but finds only 9.6% of the vegetation, because sparse desert
  shrub looks like bare ground at 10 m.
- **Labels are not the truth.** Two yearly editions of the label map disagree on 11% of the test pixels, so part of the error is
  not the model's.

## Data and licence

Contains modified Copernicus Sentinel data 2021. Labels © ESA WorldCover project / Contains
modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium, CC BY 4.0.
Code: MIT, see [LICENSE](LICENSE).
