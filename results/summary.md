# Findings brief: GeoRasterClassify

## Objective

Turn multispectral satellite imagery into a land-surface map with georeferenced outputs, and
find out whether a small CNN beats a per-pixel Random Forest on real imagery.

## Method

- Real data: 36 separated blocks (512 × 512 px, 10 m) from one Sentinel-2 pass over Las Vegas and
  Lake Mead, labelled with ESA WorldCover 2021. Five block-disjoint splits.
- Synthetic data: six generated scenes with exact labels, used as a pipeline benchmark.
- Ten input channels: six reflectance bands plus NDVI, NDWI, NDBI and BSI.

## Results

| | Random Forest | CNN (U-Net) |
| --- | ---: | ---: |
| Real accuracy, mean of 5 splits (majority class 0.650) | 0.681 | 0.864 |
| Real macro-F1 | 0.557 | 0.626 |
| Synthetic accuracy | 0.9999 | 0.9986 |
| Synthetic macro-F1 | 0.9995 | 0.9944 |

## Three takeaways

1. **The synthetic benchmark picks the wrong model.** The Random Forest wins there and loses
   clearly on real imagery, where spatial context helps.
2. **Desert vegetation is the hard class.** The CNN finds 10% of it and calls 85% bare earth.
3. **Part of the error is not the model's.** Accuracy falls at class edges and where the 2020
   and 2021 label maps disagree. Per-scene normalisation also costs the Random Forest 7 points
   of accuracy.

Numbers: [`outputs/real/summary.json`](../outputs/real/summary.json) and
[`outputs/metrics.json`](../outputs/metrics.json).
