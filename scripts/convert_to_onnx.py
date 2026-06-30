#!/usr/bin/env python3
"""
Convert PaddleOCR 2.x inference models to ONNX format.

Each PaddleOCR pipeline has three model components:
  det  — text detection (finds bounding boxes)
  rec  — text recognition (reads text in each box)
  cls  — angle classifier (rotates upside-down crops)

Model discovery order
---------------------
1. --det-dir / --rec-dir / --cls-dir  (explicit override, highest priority)
2. <project-root>/paddleocr_models/   (project-local curated models)
3. ~/.paddleocr/                      (PaddleOCR's auto-download cache)

The project-local search (step 2) is language-agnostic so that a single
multilingual det model (stored under whl/det/ml/) is found regardless of
the --lang value passed on the command line.

Prerequisites
-------------
    pip install -r scripts/requirements.txt

    # To populate ~/.paddleocr, run PaddleOCR once so it downloads the models:
    #   python -c "from paddleocr import PaddleOCR; PaddleOCR(lang='en')"

Examples
--------
    # Convert all three models for Japanese (uses paddleocr_models/ if present):
    python scripts/convert_to_onnx.py --lang japan

    # Convert only det + rec for Japanese:
    python scripts/convert_to_onnx.py --lang japan --models det rec

    # Override individual model directories:
    python scripts/convert_to_onnx.py \\
        --det-dir paddleocr_models/whl/det/ml/Multilingual_PP-OCRv3_det_infer \\
        --rec-dir paddleocr_models/whl/rec/japan/japan_PP-OCRv4_rec_infer \\
        --output-dir onnx_models

    # Skip the project-local directory entirely:
    python scripts/convert_to_onnx.py --lang en --models-dir ""
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

# Project-local curated models directory (sibling of this script's parent).
SCRIPT_DIR = Path(__file__).parent
LOCAL_MODELS_DIR = SCRIPT_DIR.parent / "paddleocr_models"

# ---------------------------------------------------------------------------
# ONNX opset to target (11 is the widest-compatible version for ORT)
# ---------------------------------------------------------------------------
OPSET = 11

# ---------------------------------------------------------------------------
# Input shapes for paddle2onnx 1.0.x (required to resolve dynamic axes).
# ---------------------------------------------------------------------------
INPUT_SHAPES: dict[str, list[int]] = {
    # Detection: batch × RGB × H × W  (H and W must be multiples of 32)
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


def _find_local_model(kind: str, local_dir: Path) -> Path | None:
    """
    Search the project-local paddleocr_models directory for a model of the given kind.

    The search is intentionally language-agnostic: a multilingual det model
    (stored under whl/det/ml/) should be found regardless of --lang.
    Returns the directory containing inference.pdmodel, or None if not found.
    """
    if not local_dir.exists():
        return None

    # Standard layout: <local_dir>/whl/<kind>/…/inference.pdmodel
    whl_kind = local_dir / "whl" / kind
    if whl_kind.exists():
        hits = sorted(whl_kind.rglob("inference.pdmodel"))
        if hits:
            return hits[-1].parent

    # Broader fallback for non-standard layouts inside the local dir
    for pdmodel in local_dir.rglob("inference.pdmodel"):
        parts = set(pdmodel.parts)
        if kind in parts or any(kind in p for p in parts):
            return pdmodel.parent

    return None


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


def _run_paddle2onnx(model_dir: Path, output_path: Path, kind: str) -> bool:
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
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
    finally:
        # paddle2onnx drops this temp file in cwd during shape inference
        for tmp in Path.cwd().glob("sym_shape_infer_temp*.onnx"):
            tmp.unlink(missing_ok=True)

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
        "--output-dir", type=Path, default=Path("onnx_models"),
        help="Root output directory. Models are written to <output-dir>/<lang>/.  Default: onnx_models",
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
    parser.add_argument(
        "--models-dir", type=Path, default=LOCAL_MODELS_DIR, metavar="DIR",
        help=(
            "Project-local models directory searched before ~/.paddleocr. "
            f"Default: {LOCAL_MODELS_DIR}. Pass '' to disable."
        ),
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
            # 1) Project-local curated models (language-agnostic search)
            local_dir = args.models_dir
            if local_dir and str(local_dir) != "":
                local_dir = local_dir.expanduser().resolve()
                model_dir = _find_local_model(kind, local_dir)
                if model_dir is not None:
                    print(f"  Source : {model_dir}  (local)")

            # 2) ~/.paddleocr cache (language-specific search)
            if model_dir is None:
                model_dir = _find_cached_model(kind, args.lang)
                if model_dir is None:
                    print(
                        f"  [SKIP] No {kind} model found for lang='{args.lang}'.\n"
                        f"  Options:\n"
                        f"    • Place models in {LOCAL_MODELS_DIR}/whl/{kind}/\n"
                        f"    • Trigger a cache download:\n"
                        f"        python -c \"from paddleocr import PaddleOCR; "
                        f"PaddleOCR(lang='{args.lang}')\"\n"
                        f"    • Pass --{kind}-dir <path> to specify the directory manually."
                    )
                    failed.append(kind)
                    continue
                print(f"  Source : {model_dir}  (cache)")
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
