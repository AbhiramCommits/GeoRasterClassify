"""Evaluation metrics, confusion matrices, comparison figures, and metrics.json."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)

from georasterclassify.classes import CLASS_IDS, CLASS_NAMES, N_CLASSES
from georasterclassify.config import PipelineConfig
from georasterclassify.models.cnn import load_cnn_model, predict_tiles
from georasterclassify.train import load_split


def _predict_rf(model: Any, features: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Predict every tile pixel with the Random Forest."""

    pixels = features.transpose(0, 2, 3, 1).reshape(-1, features.shape[1])
    predictions = model.predict(pixels.astype(np.float32))
    return predictions.reshape(labels.shape).astype(np.uint8)


def compute_metrics(
    predictions: np.ndarray,
    labels: np.ndarray,
) -> dict[str, Any]:
    """Compute accuracy, macro-F1, kappa, per-class report, and confusion matrices."""

    valid = labels > 0
    truth = labels[valid].astype(np.int32)
    predicted = predictions[valid].astype(np.int32)
    report = classification_report(
        truth,
        predicted,
        labels=list(CLASS_IDS),
        target_names=list(CLASS_NAMES),
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(truth, predicted, labels=list(CLASS_IDS))
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalised = np.divide(
        matrix, row_sums, out=np.zeros(matrix.shape, dtype=float), where=row_sums != 0
    )
    per_class = {
        name: {
            "precision": float(report[name]["precision"]),
            "recall": float(report[name]["recall"]),
            "f1": float(report[name]["f1-score"]),
            "support": int(report[name]["support"]),
        }
        for name in CLASS_NAMES
    }
    # Average over the classes the labels contain; real labels have no haul roads.
    present = [class_id for class_id in CLASS_IDS if np.any(truth == class_id)]
    return {
        "overall_accuracy": float(accuracy_score(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, labels=present, average="macro")),
        "cohen_kappa": float(cohen_kappa_score(truth, predicted)),
        "per_class": per_class,
        "confusion_matrix": matrix.astype(int).tolist(),
        "confusion_matrix_normalized": normalised.tolist(),
        "n_valid_pixels": int(truth.size),
    }


def _annotate_matrix(ax: plt.Axes, matrix: np.ndarray, fmt: str) -> None:
    """Write values inside confusion-matrix cells with contrast-aware colour."""

    maximum = matrix.max() if matrix.size else 1.0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = matrix[row, col]
            colour = "white" if value > maximum * 0.55 else "black"
            text = f"{int(round(value)):d}" if fmt == "d" else f"{value:.2f}"
            ax.text(col, row, text, ha="center", va="center", color=colour, fontsize=8)


def plot_confusion(
    metrics: dict[str, Any], model_name: str, path: Path
) -> None:
    """Save raw-count and row-normalised confusion matrices side by side."""

    counts = np.asarray(metrics["confusion_matrix"], dtype=float)
    normalised = np.asarray(metrics["confusion_matrix_normalized"], dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))
    for ax, matrix, title, fmt in (
        (axes[0], counts, "counts", "d"),
        (axes[1], normalised, "row-normalised", ".2f"),
    ):
        image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max() or 1)
        ax.set_title(f"{model_name.upper()} confusion matrix ({title})")
        ax.set_xticks(range(N_CLASSES), CLASS_NAMES, rotation=35, ha="right")
        ax.set_yticks(range(N_CLASSES), CLASS_NAMES)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        _annotate_matrix(ax, matrix, fmt)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_f1_comparison(results: dict[str, Any], path: Path) -> None:
    """Grouped per-class F1 bars for RF versus CNN."""

    x = np.arange(N_CLASSES)
    width = 0.38
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for offset, model_name in ((-width / 2, "rf"), (width / 2, "cnn")):
        if model_name not in results:
            continue
        scores = [results[model_name]["per_class"][name]["f1"] for name in CLASS_NAMES]
        bars = ax.bar(x + offset, scores, width, label=model_name.upper())
        for bar, score in zip(bars, scores, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                score + 0.012,
                f"{score:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.set_xticks(x, CLASS_NAMES, rotation=20)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("F1 score")
    ax.set_title("Per-class F1: Random Forest vs CNN")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_feature_importance(
    feature_names: list[str], importances: list[float], path: Path
) -> list[dict[str, float]]:
    """Save a sorted RF feature-importance chart and return the top five features."""

    order = np.argsort(importances)[::-1]
    names = [feature_names[index] for index in order]
    values = [float(importances[index]) for index in order]
    colours = ["#d95f02" if "norm" not in name else "#7570b3" for name in names]
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    ax.barh(range(len(names))[::-1], values, color=colours)
    ax.set_yticks(range(len(names))[::-1], names)
    ax.set_xlabel("Mean decrease in impurity")
    ax.set_title("Random Forest feature importance (orange = spectral index)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return [{"name": names[index], "importance": values[index]} for index in range(5)]


def _load_models(config: PipelineConfig) -> dict[str, Any]:
    """Load both model artifacts, raising a clear error when one is missing."""

    rf_path = config.models_dir / "rf.joblib"
    cnn_path = config.models_dir / "cnn.keras"
    missing = [str(path) for path in (rf_path, cnn_path) if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing model artifacts: {missing}; run train first")
    return {
        "rf": joblib.load(rf_path),
        "cnn": load_cnn_model(str(cnn_path)),
    }


def evaluate_models(config: PipelineConfig) -> dict[str, Any]:
    """Evaluate both models on the held-out test scene(s) and write all artifacts."""

    config.ensure_dirs()
    test = load_split(config.cache_dir, "test")
    features = np.asarray(test["features"], dtype=np.float32)
    labels = np.asarray(test["labels"]).astype(np.uint8)
    models = _load_models(config)
    results: dict[str, Any] = {"models": {}}

    inference: dict[str, tuple[np.ndarray, float]] = {}
    for name, model in models.items():
        started = time.perf_counter()
        if name == "rf":
            predictions = _predict_rf(model, features, labels)
        else:
            predictions = predict_tiles(model, features, config.cnn_batch_size)
        inference[name] = (predictions, time.perf_counter() - started)

    total_megapixels = float(labels.size) / 1e6
    train_log = {}
    log_path = config.out_dir / "train_log.json"
    if log_path.exists():
        train_log = json.loads(log_path.read_text()).get("models", {})

    for name, (predictions, seconds) in inference.items():
        metrics = compute_metrics(predictions, labels)
        metrics["inference_seconds"] = round(seconds, 6)
        metrics["inference_megapixels"] = round(total_megapixels, 6)
        metrics["inference_seconds_per_megapixel"] = round(seconds / total_megapixels, 6)
        metrics["inference_ms_per_megapixel"] = round(
            1000.0 * seconds / total_megapixels, 3
        )
        metrics["model_size_bytes"] = int(
            train_log.get(name, {}).get("model_size_bytes", 0)
        )
        metrics["train_seconds"] = float(train_log.get(name, {}).get("train_seconds", 0.0))
        results["models"][name] = metrics

    class_totals = np.bincount(labels[labels > 0].ravel(), minlength=N_CLASSES + 1)[1:]
    results["baseline_majority_accuracy"] = float(class_totals.max() / class_totals.sum())
    results["n_test_tiles"] = int(labels.shape[0])
    results["n_test_pixels"] = int(labels.size)
    results["test_megapixels"] = round(total_megapixels, 6)
    results["test_scenes"] = sorted({str(scene) for scene in test["scene_ids"]})
    results["seed"] = config.random_seed
    stats_path = config.out_dir / "dataset_stats.json"
    results["data_mode"] = (
        json.loads(stats_path.read_text()).get("source_mode", "unknown")
        if stats_path.exists()
        else "unknown"
    )
    results["best_model"] = max(
        results["models"],
        key=lambda name: (
            results["models"][name]["macro_f1"],
            results["models"][name]["overall_accuracy"],
        ),
    )

    plot_confusion(
        results["models"]["rf"], "rf", config.figures_dir / "confusion_rf.png"
    )
    plot_confusion(
        results["models"]["cnn"], "cnn", config.figures_dir / "confusion_cnn.png"
    )
    plot_f1_comparison(results["models"], config.figures_dir / "f1_comparison.png")
    if "rf" in train_log and train_log["rf"].get("feature_importances"):
        top_features = plot_feature_importance(
            [str(item) for item in test["feature_names"]],
            [float(value) for value in train_log["rf"]["feature_importances"]],
            config.figures_dir / "feature_importance.png",
        )
    else:
        top_features = []
    results["models"]["rf"]["top_features"] = top_features

    (config.out_dir / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    return results
