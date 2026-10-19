# Findings brief: GeoRasterClassify

## Objective

Build a reproducible, CPU-runnable pipeline that turns multispectral aerial/satellite
imagery into a five-class land-surface map (**water, vegetation, bare earth, built-up,
haul road**) with georeferenced GeoTIFF and polygon outputs, and compare a classical
per-pixel Random Forest with a small per-pixel CNN.

## Method

- Query a raster archive by bbox, date, and cloud cover. Earth Search STAC matched four
  real Sentinel-2 L2A scenes; because those scenes have no land-surface labels, the
  supervised run used the deterministic synthetic archive (6 scenes, 512 × 512, six
  bands, EPSG:32615, 10 m).
- Reproject and align bands on one grid, scale each band with 2nd/98th percentiles, and
  add NDVI, NDWI, NDBI, and BSI for a 10-channel feature stack.
- Tile at 64 × 64 with a scene-disjoint 4/1/1 train/val/test split (248/61/64 tiles).
  A 64-pixel buffer-free split prevents overlapping-window leakage.
- Train a 300-tree class-balanced Random Forest on 100,000 sampled pixels and a
  120,309-parameter U-Net with masked cross-entropy for 30 epochs.
- Evaluate on the held-out scene (`scene_000`) and export the RF prediction as a
  colour-mapped GeoTIFF plus dissolved GeoJSON polygons.

## Results

| Metric | Random Forest | CNN (U-Net) |
| --- | ---: | ---: |
| Overall accuracy | 0.9999 | 0.9986 |
| Macro-F1 | 0.9995 | 0.9944 |
| Cohen's κ | 0.9999 | 0.9981 |
| Training time | 41.935 s | 156.045 s |
| Model size | 2.03 MB | 1.60 MB |
| Inference (ms/MP) | 2,736.61 | 1,422.73 |

Majority-class baseline accuracy is 0.3132. The weakest class for both models is
`haul_road` (RF F1 0.9975, CNN F1 0.9752); the CNN's 95 road errors are mostly confused
with bare earth (46) and built-up (40), plus 9 with water/vegetation. The RF prediction's GeoJSON areas sum to
26,214,400 m², exactly matching the 262,144 valid 10 m pixels, and its bounds match the
source scene with 0.0 m difference on every edge.

## Three takeaways

1. **The Random Forest is the stronger baseline here.** It beats the CNN on accuracy and
   macro-F1 at less than one-third of the training time, so the CNN's spatial context does not pay
   for itself on 248 small synthetic tiles.
2. **Thin minority classes drive the remaining error.** Haul roads are 3.8% of pixels and
   only a few pixels wide; both confusion matrices concentrate there, especially against
   bare earth and built-up.
3. **Indices help selectively, not universally.** NDWI is the second most important RF
   feature, but the four indices together contribute 34.7% of importance versus 65.3% for
   the six raw bands. Real-imagery validation, better labels, and temporal stacking are
   the prerequisites before treating these numbers as operational accuracy.
