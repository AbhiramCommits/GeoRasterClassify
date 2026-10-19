"""Training orchestration for the Random Forest and CNN."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from georasterclassify.config import PipelineConfig
from georasterclassify.models.cnn import train_cnn
from georasterclassify.models.rf import train_random_forest


def load_split(cache_dir: str | Path, split: str) -> dict[str, np.ndarray]:
    """Load a cached split into an in-memory dictionary."""

    path = Path(cache_dir) / f"{split}.npz"
    if not path.exists():
        raise FileNotFoundError(f"missing cache {path}; run the prep command first")
    with np.load(path) as data:
        return {name: data[name] for name in data.files}


def _existing_log(path: Path) -> dict[str, Any]:
    """Read an existing training log so single-model reruns preserve the other entry."""

    if path.exists():
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            return {}
    return {}


def _dataset_mode(config: PipelineConfig) -> str:
    """Read the recorded data mode from dataset statistics when available."""

    stats_path = config.out_dir / "dataset_stats.json"
    if stats_path.exists():
        return json.loads(stats_path.read_text()).get("source_mode", "unknown")
    return "unknown"


def train_models(config: PipelineConfig, which: str = "both") -> dict[str, Any]:
    """Train ``rf``, ``cnn``, or ``both`` and persist artifacts plus ``train_log.json``."""

    config.ensure_dirs()
    train = load_split(config.cache_dir, "train")
    val = load_split(config.cache_dir, "val")
    log_path = config.out_dir / "train_log.json"
    log = _existing_log(log_path)
    log.update(
        {
            "generated_at": datetime.now(UTC).isoformat(),
            "data_mode": _dataset_mode(config),
            "seed": config.random_seed,
            "n_train_tiles": int(train["features"].shape[0]),
            "n_val_tiles": int(val["features"].shape[0]),
            "feature_names": [str(name) for name in train["feature_names"]],
            "models": log.get("models", {}),
        }
    )

    if which in {"rf", "both"}:
        print("Training Random Forest ...")
        result = train_random_forest(
            train,
            val,
            seed=config.random_seed,
            n_estimators=config.rf_trees,
            max_pixels_per_class=config.rf_max_pixels_per_class,
        )
        artifact = config.models_dir / "rf.joblib"
        joblib.dump(result.model, artifact, compress=3)
        node_count = int(sum(tree.tree_.node_count for tree in result.model.estimators_))
        log["models"]["rf"] = {
            "artifact": str(artifact),
            "train_seconds": round(result.train_seconds, 3),
            "val_accuracy": round(result.val_accuracy, 6),
            "n_estimators": int(config.rf_trees),
            "n_nodes": node_count,
            "n_train_pixels": result.n_train_pixels,
            "n_features": result.n_features,
            "model_size_bytes": artifact.stat().st_size,
            "feature_importances": [float(value) for value in result.feature_importances],
        }
        print(
            f"  RF done in {result.train_seconds:.1f}s; val pixel accuracy "
            f"{result.val_accuracy:.4f}; {node_count:,} nodes; {artifact.stat().st_size / 1e6:.1f} MB"
        )

    if which in {"cnn", "both"}:
        print("Training CNN ...")
        cnn_result = train_cnn(train, val, config)
        artifact = config.models_dir / "cnn.keras"
        cnn_result.model.save(artifact)
        log["models"]["cnn"] = {
            "artifact": str(artifact),
            "train_seconds": round(cnn_result.train_seconds, 3),
            "val_accuracy": round(cnn_result.val_accuracy, 6),
            "n_params": int(cnn_result.model.count_params()),
            "epochs_run": cnn_result.epochs_run,
            "best_val_loss": round(cnn_result.best_val_loss, 6),
            "model_size_bytes": artifact.stat().st_size,
        }
        print(
            f"  CNN done in {cnn_result.train_seconds:.1f}s ({cnn_result.epochs_run} epochs); "
            f"val pixel accuracy {cnn_result.val_accuracy:.4f}; "
            f"{cnn_result.model.count_params():,} params; {artifact.stat().st_size / 1e6:.1f} MB"
        )

    log_path.write_text(json.dumps(log, indent=2) + "\n")
    print(f"wrote {log_path}")
    return log
