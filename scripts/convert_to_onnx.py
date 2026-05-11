#!/usr/bin/env python3
"""
Convert PaddleOCR 2.x inference models to ONNX format.

Each PaddleOCR pipeline has three model components:
  det  — text detection (finds bounding boxes)
  rec  — text recognition (reads text in each box)
  cls  — angle classifier (rotates upside-down crops)

The script discovers cached model files that PaddleOCR downloads to
~/.paddleocr on first use, then converts each one with paddle2onnx.

Prerequisites
-------------
    pip install -r scripts/requirements.txt

    # The target language models must already be cached locally.
    # The easiest way is to run the backend once so PaddleOCR downloads them:
    #   python -c "from paddleocr import PaddleOCR; PaddleOCR(lang='en')"

Examples
--------
    # Convert all three models for English (auto-discover cache):
    python scripts/convert_to_onnx.py --lang en --output-dir models/onnx

    # Convert only det + rec for Japanese:
    python scripts/convert_to_onnx.py --lang japan --models det rec

    # Override individual model directories:
    python scripts/convert_to_onnx.py \\
        --det-dir ~/.paddleocr/whl/det/en/en_PP-OCRv3_det_infer \\
        --rec-dir ~/.paddleocr/whl/rec/en/en_PP-OCRv3_rec_infer \\
        --output-dir models/onnx
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# ONNX opset to target (11 is the widest-compatible version for ORT)
# ---------------------------------------------------------------------------
OPSET = 11

# ---------------------------------------------------------------------------
# Input shapes fed to paddle2onnx so it can resolve dynamic axes.
# -1 means "dynamic" (batch or width).  Adjust if you need different sizes.
# ---------------------------------------------------------------------------
INPUT_SHAPES: dict[str, list[int]] = {
    # Detection: batch × RGB × H × W  (height and width must be multiples of 32)
    "det": [-1, 3, 960, 960],
    # Recognition: batch × RGB × fixed-height-32 × dynamic-width
    "rec": [-1, 3, 32, -1],
    # Classifier: batch × RGB × fixed-height-48 × dynamic-width
    "cls": [-1, 3, 48, -1],
}

# cls models are shared across languages in PaddleOCR (always stored under "ch")
CLS_LANG = "ch"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _check_paddle2onnx() -> None:
    if shutil.which("paddle2onnx") is None:
        sys.exit(
            "paddle2onnx not found.\n"
            "Install it with:  pip install -r scripts/requirements.txt"
        )


def _find_cached_model(kind: str, lang: str) -> Path | None:
    """
    Search ~/.paddleocr for the inference model directory of a given kind/lang.

    Returns the directory that contains inference.pdmodel, or None if not found.
    """
    base = Path.home() / ".paddleocr"
    if not base.exists():
        return None

    search_lang = CLS_LANG if kind == "cls" else lang

    # PaddleOCR 2.x standard layout: ~/.paddleocr/whl/<kind>/<lang>/<name>/
    narrow = base / "whl" / kind / search_lang
    if narrow.exists():
        hits = sorted(narrow.rglob("inference.pdmodel"))
        if hits:
            # If several versions exist, prefer the most recent (alphabetical last)
            return hits[-1].parent

    # Fallback: broader recursive scan (catches non-standard installs)
    for pdmodel in base.rglob("inference.pdmodel"):
        parts = set(pdmodel.parts)
        if kind in parts or any(kind in p for p in parts):
            if search_lang in parts or any(search_lang in p for p in parts):
                return pdmodel.parent

    return None


def _run_paddle2onnx(
    model_dir: Path,
    output_path: Path,
    kind: str,
) -> bool:
    """
    Call the paddle2onnx CLI to convert one model.  Returns True on success.
    """
    shape_dict = json.dumps({"x": INPUT_SHAPES[kind]})

    cmd: list[str] = [
        "paddle2onnx",
        "--model_dir",        str(model_dir),
        "--model_filename",   "inference.pdmodel",
        "--params_filename",  "inference.pdiparams",
        "--save_file",        str(output_path),
        "--opset_version",    str(OPSET),
        "--input_shape_dict", shape_dict,
        "--enable_onnx_checker", "True",
    ]

    print(f"  $ {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.stdout.strip():
        print(f"  {result.stdout.strip()}")
    if result.returncode != 0:
        print(f"  [ERROR]\n{result.stderr.strip()}", file=sys.stderr)
        return False

    print(f"  -> {output_path}  ({output_path.stat().st_size / 1_048_576:.1f} MB)")
    return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert PaddleOCR 2.x models to ONNX",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--lang", default="en",
        help="PaddleOCR language code (en | ch | japan | korean | french | …).  Default: en",
    )
    parser.add_argument(
        "--models", nargs="+", choices=["det", "rec", "cls"],
        default=["det", "rec", "cls"],
        metavar="MODEL",
        help="Which components to convert: det rec cls (default: all three)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("models/onnx"),
        help="Root output directory. Models are written to <output-dir>/<lang>/.  Default: models/onnx",
    )
    parser.add_argument(
        "--det-dir", type=Path, metavar="DIR",
        help="Manually specify the detection model directory (overrides auto-discovery)",
    )
    parser.add_argument(
        "--rec-dir", type=Path, metavar="DIR",
        help="Manually specify the recognition model directory (overrides auto-discovery)",
    )
    parser.add_argument(
        "--cls-dir", type=Path, metavar="DIR",
        help="Manually specify the classifier model directory (overrides auto-discovery)",
    )
    args = parser.parse_args()

    _check_paddle2onnx()

    output_dir = args.output_dir / args.lang
    output_dir.mkdir(parents=True, exist_ok=True)

    manual: dict[str, Path | None] = {
        "det": args.det_dir,
        "rec": args.rec_dir,
        "cls": args.cls_dir,
    }

    succeeded: list[str] = []
    failed: list[str] = []

    for kind in args.models:
        print(f"\n── {kind.upper()} {'─' * (50 - len(kind))}")

        model_dir = manual[kind]

        if model_dir is None:
            model_dir = _find_cached_model(kind, args.lang)
            if model_dir is None:
                print(
                    f"  [SKIP] No cached {kind} model found for lang='{args.lang}'.\n"
                    f"  Trigger a download first:\n"
                    f"    python -c \"from paddleocr import PaddleOCR; "
                    f"PaddleOCR(lang='{args.lang}')\"\n"
                    f"  Or pass --{kind}-dir <path> to specify the directory manually."
                )
                failed.append(kind)
                continue
            print(f"  Source : {model_dir}")
        else:
            model_dir = model_dir.expanduser().resolve()
            print(f"  Source : {model_dir}  (manual)")

        pdmodel = model_dir / "inference.pdmodel"
        pdiparams = model_dir / "inference.pdiparams"
        for f in (pdmodel, pdiparams):
            if not f.exists():
                print(f"  [ERROR] Missing file: {f}", file=sys.stderr)
                failed.append(kind)
                break
        else:
            output_path = output_dir / f"{kind}.onnx"
            ok = _run_paddle2onnx(model_dir, output_path, kind)
            (succeeded if ok else failed).append(kind)

    # Summary
    print("\n── Summary " + "─" * 42)
    if succeeded:
        print(f"  Converted : {', '.join(succeeded)}")
    if failed:
        print(f"  Failed    : {', '.join(failed)}")
    print(f"  Output dir: {output_dir.resolve()}")

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
