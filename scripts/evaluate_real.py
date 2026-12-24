#!/usr/bin/env python
"""Train and score both models on the real archive, and measure where they go wrong.

``run --seed N`` makes one block-disjoint split, trains both models and scores them on
the held-out blocks. ``summary`` combines the seeds into ``outputs/real/summary.json``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
import rasterio
from sklearn.metrics import f1_score

from georasterclassify.archive import local_scene_refs, query_scenes, read_scene_stack
from georasterclassify.classes import CLASS_IDS, CLASS_NAMES
from georasterclassify.config import PipelineConfig
from georasterclassify.evaluate import compute_metrics, evaluate_models
from georasterclassify.models.cnn import load_cnn_model, predict_tiles
from georasterclassify.models.rf import train_random_forest
from georasterclassify.preprocess import build_feature_stack, make_datasets
from georasterclassify.train import load_split, train_models

MODELS = ("rf", "cnn")


def predict(name: str, model, features: np.ndarray) -> np.ndarray:
    """Class ids for ``[N, C, H, W]`` tiles from either model."""

    if name == "cnn":
        return predict_tiles(model, features)
    n, c, h, w = features.shape
    return model.predict(features.transpose(0, 2, 3, 1).reshape(-1, c)).reshape(n, h, w)


def load_models(directory: Path) -> dict:
    return {
        "rf": joblib.load(directory / "rf.joblib"),
        "cnn": load_cnn_model(str(directory / "cnn.keras")),
    }


def class_edges(labels: np.ndarray) -> np.ndarray:
    """True where a pixel touches (8 neighbours) a pixel of another class."""

    padded = np.pad(labels, 1, mode="edge")
    h, w = labels.shape
    edge = np.zeros(labels.shape, dtype=bool)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            edge |= padded[dy : dy + h, dx : dx + w] != labels
    return edge


def read_tif(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read(1)


def cut(raster_by_scene: dict[str, np.ndarray], split: dict[str, np.ndarray]) -> np.ndarray:
    """Cut the split's tiles out of whole-block rasters."""

    tiles = [
        raster_by_scene[str(scene)][..., r : r + h, c : c + w]
        for scene, (r, c, h, w) in zip(split["scene_ids"], split["windows"], strict=True)
    ]
    return np.stack(tiles)


def accuracy(predicted: np.ndarray, truth: np.ndarray, where: np.ndarray) -> dict:
    """Accuracy, macro-F1 and pixel count inside a mask."""

    where = where & (truth > 0)
    if not where.any():
        return {"pixels": 0}
    t, p = truth[where], predicted[where]
    present = np.unique(t)
    return {
        "pixels": int(where.sum()),
        "accuracy": float((t == p).mean()),
        "macro_f1": float(f1_score(t, p, labels=present, average="macro")),
    }


def scene_features(archive: Path, scene_ids: set[str], config: PipelineConfig) -> dict:
    """Pipeline features and raw reflectance for some blocks of an archive."""

    out = {}
    for ref in local_scene_refs(archive):
        if ref.id in scene_ids:
            stack, _ = read_scene_stack(ref, config)
            out[ref.id] = (build_feature_stack(stack, config.bands), stack)
    return out


def raw_split(split: dict[str, np.ndarray], config: PipelineConfig) -> dict[str, np.ndarray]:
    """The same tiles with unscaled reflectance in place of the per-block stretch."""

    scenes = scene_features(config.archive_dir, set(map(str, split["scene_ids"])), config)
    raw = np.nan_to_num(cut({k: v[1] for k, v in scenes.items()}, split))
    features = split["features"].copy()
    features[:, : raw.shape[1]] = raw
    return {**split, "features": features}


def run(args: argparse.Namespace) -> None:
    base = PipelineConfig.from_yaml(args.config)
    config = replace(
        base,
        random_seed=args.seed,
        out_dir=base.out_dir / f"seed_{args.seed}",
        cache_dir=base.cache_dir / f"seed_{args.seed}",
    )
    config.ensure_dirs()
    query = query_scenes(config, require_labels=True)
    make_datasets(query.scenes, config, source_mode=query.source_mode)
    train_models(config, "both")
    metrics = evaluate_models(config)

    test = load_split(config.cache_dir, "test")
    truth = test["labels"]
    ids = set(map(str, test["scene_ids"]))
    models = load_models(config.models_dir)
    predictions = {m: predict(m, models[m], test["features"]) for m in MODELS}
    result: dict = {
        "seed": args.seed,
        "test_blocks": sorted(ids),
        "majority_accuracy": metrics["baseline_majority_accuracy"],
        "models": {m: compute_metrics(predictions[m], truth) for m in MODELS},
    }

    # Mixed pixels: 10 m pixels beside another class against pixels inside a patch.
    labels = {i: read_tif(config.archive_dir / f"{i}_label.tif") for i in ids}
    edge = cut({i: class_edges(a) for i, a in labels.items()}, test)
    # Label noise: pixels where the 2020 and 2021 editions of the map disagree.
    earlier = {i: read_tif(Path(args.labels_2020) / f"{i}_label.tif") for i in ids}
    changed = cut(earlier, test) != truth
    result["groups"] = {
        m: {
            "inside_patches": accuracy(p, truth, ~edge),
            "class_edges": accuracy(p, truth, edge),
            "editions_agree": accuracy(p, truth, ~changed),
            "editions_disagree": accuracy(p, truth, changed),
            "inside_and_agree": accuracy(p, truth, ~edge & ~changed),
        }
        for m, p in predictions.items()
    }

    # Clouds: the same blocks and labels on a partly cloudy date.
    cloudy = Path(args.cloudy)
    cloudy_features = scene_features(cloudy, ids, config)
    if set(cloudy_features) == ids:
        tiles = np.nan_to_num(cut({k: v[0] for k, v in cloudy_features.items()}, test))
        hidden = cut({i: read_tif(cloudy / f"{i}_mask.tif") for i in ids}, test) == 1
        result["clouds"] = {}
        for m in MODELS:
            on_cloudy = predict(m, models[m], tiles)
            result["clouds"][m] = {
                "hidden_pixels": accuracy(on_cloudy, truth, hidden),
                "hidden_pixels_on_clear_date": accuracy(predictions[m], truth, hidden),
                "visible_pixels": accuracy(on_cloudy, truth, ~hidden),
                "visible_pixels_on_clear_date": accuracy(predictions[m], truth, ~hidden),
            }

    # Per-block stretch: the same forest on unscaled reflectance.
    raw = {s: raw_split(load_split(config.cache_dir, s), config) for s in ("train", "val")}
    forest = train_random_forest(
        raw["train"],
        raw["val"],
        seed=args.seed,
        n_estimators=config.rf_trees,
        max_pixels_per_class=config.rf_max_pixels_per_class,
        n_jobs=4,
    ).model
    result["rf_unscaled_reflectance"] = compute_metrics(
        predict("rf", forest, raw_split(test, config)["features"]), truth
    )

    # Models trained on synthetic scenes, applied to the real test blocks.
    synthetic = Path(args.synthetic_models)
    if (synthetic / "rf.joblib").exists() and (synthetic / "cnn.keras").exists():
        result["trained_on_synthetic"] = {
            m: compute_metrics(predict(m, model, test["features"]), truth)
            for m, model in load_models(synthetic).items()
        }
    path = base.out_dir / "seeds" / f"seed_{args.seed}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {path}")


def spread(values: list[float]) -> dict:
    return {
        "mean": round(float(np.mean(values)), 4),
        "min": round(float(min(values)), 4),
        "max": round(float(max(values)), 4),
    }


def model_summary(entries: list[dict]) -> dict:
    """Mean and range over the seeds, plus the pooled confusion matrix."""

    matrix = np.sum([e["confusion_matrix"] for e in entries], axis=0)
    out = {k: spread([e[k] for e in entries]) for k in ("overall_accuracy", "macro_f1", "cohen_kappa")}
    out["per_class_f1"] = {
        name: spread([e["per_class"][name]["f1"] for e in entries if e["per_class"][name]["support"]])
        for name in CLASS_NAMES
        if any(e["per_class"][name]["support"] for e in entries)
    }
    recall, precision = matrix.sum(axis=1), matrix.sum(axis=0)
    out["pooled_per_class"] = {
        name: {
            "precision": round(float(matrix[i, i] / max(precision[i], 1)), 4),
            "recall": round(float(matrix[i, i] / max(recall[i], 1)), 4),
            "pixels": int(recall[i]),
        }
        for i, name in enumerate(CLASS_NAMES)
        if recall[i]
    }
    out["pooled_confusion_matrix"] = {"classes": list(CLASS_IDS), "rows_true": matrix.tolist()}
    return out


def pooled_groups(entries: list[dict]) -> dict:
    """Accuracy of each pixel group with the seeds' pixels pooled."""

    out = {}
    for group in entries[0]:
        used = [e[group] for e in entries if e[group]["pixels"]]
        pixels = sum(u["pixels"] for u in used)
        out[group] = {
            "pixels": pixels,
            "accuracy": round(sum(u["accuracy"] * u["pixels"] for u in used) / max(pixels, 1), 4),
        }
    return out


def summary(args: argparse.Namespace) -> None:
    base = PipelineConfig.from_yaml(args.config)
    seeds = [json.loads(p.read_text()) for p in sorted((base.out_dir / "seeds").glob("seed_*.json"))]
    out: dict = {
        "seeds": [s["seed"] for s in seeds],
        "majority_accuracy": spread([s["majority_accuracy"] for s in seeds]),
        "models": {m: model_summary([s["models"][m] for s in seeds]) for m in MODELS},
        "rf_unscaled_reflectance": model_summary([s["rf_unscaled_reflectance"] for s in seeds]),
        "groups": {m: pooled_groups([s["groups"][m] for s in seeds]) for m in MODELS},
    }
    with_clouds = [s for s in seeds if "clouds" in s]
    if with_clouds:
        out["clouds"] = {m: pooled_groups([s["clouds"][m] for s in with_clouds]) for m in MODELS}
        out["clouds"]["seeds"] = [s["seed"] for s in with_clouds]
    if all("trained_on_synthetic" in s for s in seeds):
        out["trained_on_synthetic"] = {
            m: model_summary([s["trained_on_synthetic"][m] for s in seeds]) for m in MODELS
        }
    path = base.out_dir / "summary.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {path} from {len(seeds)} seeds")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "summary"])
    parser.add_argument("--config", default="configs/real.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--labels-2020", default="data/real_2020")
    parser.add_argument("--cloudy", default="data/real_cloudy")
    parser.add_argument("--synthetic-models", default="outputs/models")
    args = parser.parse_args()
    {"run": run, "summary": summary}[args.command](args)


if __name__ == "__main__":
    main()
