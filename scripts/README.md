# Model conversion: PP-OCR to ONNX and TensorFlow

There are two steps, each with its own script:

1. `convert_to_onnx.py`: Paddle inference format to ONNX
2. `convert_to_tf.py`: ONNX to TensorFlow SavedModel
   ([details](#converting-onnx-to-tensorflow))

`convert_to_onnx.py` converts PP-OCR models from the Paddle inference format to
ONNX. It reads from `paddleocr_models/` and writes to `onnx_models/<lang>/`.

For background on the ONNX format itself, see the [main README](../README.md).

## Quick start

Run from the project root:

```bash
python3 -m venv scripts/venv
source scripts/venv/bin/activate
pip install -r scripts/requirements.txt

python scripts/convert_to_onnx.py --lang japan
```

This overwrites `onnx_models/japan/{det,rec,cls}.onnx`. The source models are
already in the repository, so nothing needs to be downloaded. It has been
tested with Python 3.9 on macOS (Apple Silicon).

Keep the pinned `paddle2onnx==1.0.9`. Newer releases (1.3.x and up) target
PaddlePaddle 3.x models and don't handle these `.pdmodel` files.

## Where the original models are stored

```
paddleocr_models/whl/
├── det/ml/Multilingual_PP-OCRv3_det_infer/      # text detection, multilingual
├── rec/japan/japan_PP-OCRv4_rec_infer/          # text recognition, Japanese
└── cls/ch_ppocr_mobile_v2.0_cls_infer/          # text angle, shared by all languages
```

Each model folder contains:

| File | Contents | Needed for conversion? |
|---|---|---|
| `inference.pdmodel` | Network graph | Yes |
| `inference.pdiparams` | Weights | Yes |
| `inference.pdiparams.info` | Extra parameter metadata | No |

The layout is the same as PaddleOCR 2.x's download cache, `~/.paddleocr/`.
The backend doesn't use this folder; it is only the source for conversion.

The character dictionary is stored separately, in `backend/dicts/`.

## How the converter works

For each of `det`, `rec` and `cls`, the script:

1. **Finds the source folder**, using the first match from:
   1. `--det-dir`, `--rec-dir` or `--cls-dir`
   2. `paddleocr_models/` (or the folder given by `--models-dir`)
   3. `~/.paddleocr/`
2. **Checks** that `inference.pdmodel` and `inference.pdiparams` exist.
3. **Runs the `paddle2onnx` CLI** with opset 11 and the ONNX checker enabled.
4. **Writes** `<output-dir>/<lang>/<kind>.onnx`.

If a model is missing or fails to convert, the script continues with the
others, lists the failures in the summary and exits with status 1.

### Input shapes of the converted models

| Model | Input `x` (N, C, H, W) |
|---|---|
| `det.onnx` | `N × 3 × 960 × 960` |
| `rec.onnx` | `N × 3 × 48 × W` |
| `cls.onnx` | `N × 3 × H × W` |

`N`, `H` and `W` accept any size at the ONNX level. The numbers are fixed, and
onnxruntime rejects anything else.

The script requests shapes through `INPUT_SHAPES`, but `paddle2onnx` doesn't
always apply them: it requests height 32 for `rec` and 48 for `cls`, and the
exported models have the shapes above. Check the exported file, not the script.

## Options

| Option | Default | Purpose |
|---|---|---|
| `--lang` | `en` | Output subfolder, and the language to look for in `~/.paddleocr/` |
| `--models` | `det rec cls` | Which models to convert |
| `--output-dir` | `onnx_models` | Output root, relative to the current directory |
| `--models-dir` | `<project>/paddleocr_models` | Folder searched before `~/.paddleocr/` |
| `--det-dir`, `--rec-dir`, `--cls-dir` | none | Use this exact model folder |

## Converting ONNX to TensorFlow

Use a separate virtual environment, because the Paddle converter needs older
packages:

```bash
python3.11 -m venv scripts/venv-tf
source scripts/venv-tf/bin/activate
pip install -r scripts/requirements-tf.txt

python scripts/convert_to_tf.py --lang japan
```

This overwrites `tf_models/japan/{det,rec,cls}/`. The script rebuilds each ONNX
graph from TensorFlow ops, then runs both versions on random input and fails if
any output differs by more than 0.001. It supports only the ONNX operators that
these models use, and stops with an error on any other.

The TensorFlow models take channels-last input (`N, H, W, C`), unlike the ONNX
models (`N, C, H, W`). The fixed sizes are the same.

## Converting another language

**Pass `--rec-dir` explicitly.** The search in `paddleocr_models/` ignores
`--lang`, so `--lang en` on its own converts the *Japanese* recognition model
and saves it as `onnx_models/en/rec.onnx`, with no warning.

Put the new model in `paddleocr_models/whl/rec/<lang>/`, then run, for example:

```bash
python scripts/convert_to_onnx.py --lang en \
    --rec-dir paddleocr_models/whl/rec/en/<model-folder>
```

`det` and `cls` can still be found automatically, as they aren't specific to
Japanese.

To use the new language in the backend, also:

1. Run `python scripts/convert_to_tf.py --lang en`.
2. Copy the matching dictionary from PaddleOCR to `backend/dicts/en_dict.txt`.
3. Set `OCR_LANG=en` in `docker-compose.dev.yml`.

## Troubleshooting

- **`paddle2onnx not found`**: activate the virtual environment first. The
  script looks for the command on your `PATH`.
- **`[SKIP] No det model found`** when using `~/.paddleocr/`: that search
  matches on the language name, but the multilingual detection model is stored
  under `ml`. Pass `--det-dir`.
- **`--models-dir ""` still uses the local models**: the empty value is treated
  as the current directory, so it doesn't disable the local search as the help
  text says. Use the `--*-dir` options instead.
- **`--input_shape_dict is deprecated`**: this warning from `paddle2onnx` is
  expected and harmless.
