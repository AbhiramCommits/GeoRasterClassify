#!/usr/bin/env python
"""CLI wrapper for the deterministic synthetic archive generator."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from georasterclassify.synth import make_synthetic_archive  # noqa: E402


def main() -> None:
    """Parse arguments and build the archive."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/archive", help="output archive directory")
    parser.add_argument("--n-scenes", type=int, default=6, help="number of scenes")
    parser.add_argument("--size", type=int, default=512, help="scene width/height in pixels")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    args = parser.parse_args()
    manifest = make_synthetic_archive(args.out, args.n_scenes, args.size, args.seed)
    print(
        f"Wrote {manifest['n_scenes']} scenes ({manifest['size']}x{manifest['size']}, "
        f"{manifest['crs']}) to {args.out}"
    )


if __name__ == "__main__":
    main()
