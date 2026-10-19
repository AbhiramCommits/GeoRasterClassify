"""Command-line interface for GeoRasterClassify."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from georasterclassify.archive import (
    query_scenes,
    read_scene_stack,
    scene_shape,
    search_local,
)
from georasterclassify.config import PipelineConfig
from georasterclassify.evaluate import evaluate_models
from georasterclassify.predict import (
    load_prediction_model,
    make_scene_overview,
    predict_scene,
    prediction_to_geojson,
    verify_georeferencing,
    write_prediction_raster,
)
from georasterclassify.preprocess import make_datasets
from georasterclassify.train import train_models

LOGGER = logging.getLogger(__name__)


def _json_default(value: Any) -> Any:
    """JSON encoder for datetimes and paths."""

    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serialisable: {type(value)!r}")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write indented JSON, creating the parent directory."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n")


def _load_config(args: argparse.Namespace) -> PipelineConfig:
    """Load and validate config, then create output directories."""

    config = PipelineConfig.from_yaml(args.config)
    config.ensure_dirs()
    return config


def command_query(args: argparse.Namespace) -> int:
    """Query the archive and write a scene inventory report."""

    config = _load_config(args)
    result = query_scenes(config)
    rows: list[dict[str, Any]] = []
    header = f"{'id':<28} {'date':<12} {'cloud %':>7} {'crs':<12} {'shape':>12} {'source':<8}"
    print(header)
    print("-" * len(header))
    for scene in result.scenes:
        shape = scene_shape(scene)
        shape_text = f"{shape[0]}x{shape[1]}" if shape else "n/a"
        rows.append(
            {
                **scene.as_dict(),
                "shape": list(shape[:2]) if shape else None,
            }
        )
        print(
            f"{scene.id[:28]:<28} {scene.datetime.date().isoformat():<12} "
            f"{scene.cloud_cover:>7.2f} {str(scene.crs):<12} {shape_text:>12} {scene.source:<8}"
        )
    if not result.scenes:
        print("No scenes matched the configured filters.")
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "source_mode": result.source_mode,
        "fallback_reason": result.fallback_reason,
        "stac_error": result.stac_error,
        "n_scenes": len(result.scenes),
        "config": {
            "bbox": list(config.bbox),
            "date_start": config.date_start,
            "date_end": config.date_end,
            "max_cloud_cover": config.max_cloud_cover,
            "target_crs": config.target_crs,
            "bands": config.bands,
        },
        "scenes": rows,
    }
    _write_json(config.out_dir / "query_report.json", report)
    print(f"\nsource_mode={result.source_mode}  scenes={len(result.scenes)}")
    print(f"wrote {config.out_dir / 'query_report.json'}")
    return 0 if result.scenes else 1


def command_prep(args: argparse.Namespace) -> int:
    """Query labelled scenes, build features, and cache scene-disjoint tile splits."""

    config = _load_config(args)
    result = query_scenes(config, require_labels=True)
    if not result.scenes:
        print("No labelled scenes matched; run scripts/make_synthetic_archive.py first.")
        return 1
    if result.fallback_reason:
        print(f"note: {result.fallback_reason}")
    stats = make_datasets(
        result.scenes,
        config,
        source_mode=result.source_mode,
        fallback_reason=result.fallback_reason,
    )
    shape = stats["feature_stack_shape"]
    print(f"feature stack: {tuple(shape)} ({stats['n_features']} features per pixel)")
    for split_name, split in stats["splits"].items():
        counts = split["class_pixel_counts"]
        count_text = ", ".join(f"{name}={counts[name]}" for name in counts)
        print(
            f"{split_name:<5} {split['n_tiles']:>4} tiles from {len(split['scenes'])} scenes "
            f"[{count_text}]"
        )
    print(f"source_mode={stats['source_mode']}")
    print(f"wrote {config.cache_dir}/{{train,val,test}}.npz and outputs/dataset_stats.json")
    return 0


def command_train(args: argparse.Namespace) -> int:
    """Train the requested model(s) and log wall-clock time and capacity."""

    config = _load_config(args)
    try:
        log = train_models(config, args.model)
    except FileNotFoundError as exc:
        print(str(exc))
        return 1
    print(f"trained: {', '.join(sorted(log['models']))}")
    return 0


def command_evaluate(args: argparse.Namespace) -> int:
    """Evaluate both trained models and write metrics plus all figures."""

    config = _load_config(args)
    try:
        results = evaluate_models(config)
    except FileNotFoundError as exc:
        print(str(exc))
        return 1
    print(f"data_mode={results['data_mode']}  test_scenes={results['test_scenes']}")
    print(f"majority-class baseline accuracy: {results['baseline_majority_accuracy']:.4f}")
    for name, metrics in results["models"].items():
        print(
            f"{name.upper():<3} accuracy={metrics['overall_accuracy']:.4f} "
            f"macro_f1={metrics['macro_f1']:.4f} kappa={metrics['cohen_kappa']:.4f} "
            f"inference={metrics['inference_ms_per_megapixel']:.1f} ms/MP"
        )
        for class_label, values in metrics["per_class"].items():
            print(
                f"    {class_label:<11} P={values['precision']:.4f} "
                f"R={values['recall']:.4f} F1={values['f1']:.4f} n={values['support']}"
            )
    print("top RF features:")
    for item in results["models"]["rf"].get("top_features", []):
        print(f"    {item['name']:<10} {item['importance']:.4f}")
    print(f"best_model={results['best_model']}")
    print(f"wrote {config.out_dir / 'metrics.json'} and figures in {config.figures_dir}")
    return 0


def command_predict(args: argparse.Namespace) -> int:
    """Predict one scene, verify georeferencing, and export GeoJSON plus overview."""

    config = _load_config(args)
    stats_path = config.out_dir / "dataset_stats.json"
    scene_id = args.scene
    if scene_id is None and stats_path.exists():
        stats = json.loads(stats_path.read_text())
        test_scenes = stats.get("splits", {}).get("test", {}).get("scenes", [])
        scene_id = test_scenes[0] if test_scenes else None
    scenes = search_local(config.archive_dir, config)
    if not scenes:
        print("No local scenes found; run prep or the synthetic generator first.")
        return 1
    scene = next((item for item in scenes if item.id == scene_id), scenes[0])
    try:
        model, model_name = load_prediction_model(config, args.model)
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc))
        return 1

    prediction, profile = predict_scene(model, scene, config, model_name=model_name)
    raster_path = config.predictions_dir / f"{scene.id}_pred.tif"
    write_prediction_raster(prediction, profile, raster_path)
    checks = verify_georeferencing(raster_path, next(iter(scene.asset_hrefs.values())))
    geojson_path = config.predictions_dir / f"{scene.id}_pred.geojson"
    polygon_summary = prediction_to_geojson(raster_path, geojson_path)
    stack, _ = read_scene_stack(scene, config)
    overview_path = make_scene_overview(
        stack,
        prediction,
        config.figures_dir / "scene_overview.png",
        config.bands,
        title=f"{scene.id} - {model_name.upper()} prediction",
    )
    print(f"model={model_name} scene={scene.id} shape={prediction.shape}")
    print(f"valid pixels: {int(np.count_nonzero(prediction != 255)):,}")
    print(f"georeferencing: {checks}")
    print(f"polygon areas (m^2): {polygon_summary['areas_m2']}")
    print(
        f"wrote {raster_path}, {geojson_path}, and {overview_path}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argparse command tree."""

    parser = argparse.ArgumentParser(prog="georasterclassify", description=__doc__)
    parser.add_argument("--log-level", default="INFO", help="Python logging level")
    subparsers = parser.add_subparsers(dest="command", required=True)

    query = subparsers.add_parser("query", help="query the archive and list scenes")
    query.add_argument("--config", default="configs/default.yaml")
    query.set_defaults(func=command_query)

    prep = subparsers.add_parser("prep", help="build feature stacks and tile caches")
    prep.add_argument("--config", default="configs/default.yaml")
    prep.set_defaults(func=command_prep)

    train = subparsers.add_parser("train", help="train Random Forest and/or CNN")
    train.add_argument("--config", default="configs/default.yaml")
    train.add_argument("--model", choices=["rf", "cnn", "both"], default="both")
    train.set_defaults(func=command_train)

    evaluate = subparsers.add_parser("evaluate", help="evaluate RF and CNN on the test split")
    evaluate.add_argument("--config", default="configs/default.yaml")
    evaluate.set_defaults(func=command_evaluate)

    predict = subparsers.add_parser("predict", help="predict a scene and export GeoTIFF/GeoJSON")
    predict.add_argument("--config", default="configs/default.yaml")
    predict.add_argument("--model", choices=["rf", "cnn", "best"], default="best")
    predict.add_argument("--scene", default=None, help="local scene id (default: first test scene)")
    predict.set_defaults(func=command_predict)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point used by ``python -m georasterclassify.cli``."""

    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
