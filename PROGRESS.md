# Progress

## Done

- **Real imagery.** `scripts/make_real_archive.py` builds a labelled archive from Sentinel-2
  scenes found with the pipeline's own STAC query: 36 blocks over Las Vegas and Lake Mead,
  2021-09-07.
- **Real labels.** ESA WorldCover 2021, mapped to four of the five classes. It has no haul-road
  class.
- **Synthetic against real.** Five block-disjoint splits, plus class confusion, class edges,
  label editions, clouds, and models trained on synthetic scenes only
  (`outputs/real/summary.json`).
- **README** rewritten around the real results.

## Fixed on the way

- A fresh install was broken: the newest Keras does not work with the pinned NumPy. Keras is now
  pinned.
- Macro-F1 no longer averages in classes that do not occur in the labels.
- A local archive now reports its own data source instead of always "synthetic".

## Open

- Per-scene normalisation costs the Random Forest accuracy on real data. The default was not
  changed.

## Blocked

- Nothing.
