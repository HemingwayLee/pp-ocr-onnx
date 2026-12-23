"""
Convert the PP-OCR ONNX models to TensorFlow SavedModels.

    onnx_models/<lang>/{det,rec,cls}.onnx  ->  tf_models/<lang>/{det,rec,cls}/

Each ONNX graph is replayed node by node with native TensorFlow ops, traced
into a tf.function and saved. The weights are embedded in the graph as
constants. Only the operators PP-OCR uses are supported; anything else raises
an error instead of producing a wrong model.

Every exported model is reloaded and compared with onnxruntime on random input.

Usage (from the project root):

    pip install -r scripts/requirements-tf.txt
    python scripts/convert_to_tf.py --lang japan

The exported signature is NHWC (TensorFlow's native layout), not NCHW:

    det  x: (N, 960, 960, 3)  ->  (N, 1, 960, 960)  text probability map
    rec  x: (N, 48, W, 3)     ->  (N, T, vocab)     per-step probabilities
    cls  x: (N, H, W, 3)      ->  (N, 2)            [0 deg, 180 deg]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import tensorflow as tf
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parent.parent
MODELS = ("det", "rec", "cls")

# NHWC shapes used to verify the exported models
VERIFY_SHAPES = {
    "det": [(1, 960, 960, 3)],
    "rec": [(1, 48, 320, 3), (3, 48, 517, 3)],
    "cls": [(1, 48, 192, 3), (3, 48, 192, 3)],
}
TOLERANCE = 1e-3

TO_NHWC = (0, 2, 3, 1)
TO_NCHW = (0, 3, 1, 2)
NHWC_AXIS = {0: 0, 1: 3, 2: 1, 3: 2}  # NCHW axis -> NHWC axis

ELEMENTWISE = {
    "Add": tf.add,
    "Sub": tf.subtract,
    "Mul": tf.multiply,
    "Div": tf.divide,
    "Pow": tf.pow,
}
UNARY = {"Relu": tf.nn.relu, "Sigmoid": tf.sigmoid, "Sqrt": tf.sqrt}


class OnnxGraph:
    """Evaluates an ONNX graph with TensorFlow ops.

    Feature maps stay in NHWC between ops, because TensorFlow's CPU kernels
    require it. `self.nhwc` holds the names of tensors currently stored that
    way; they are transposed back only when an op needs the original layout.
    """

    def __init__(self, model: onnx.ModelProto) -> None:
        self.graph = model.graph
        self.constants = {
            t.name: numpy_helper.to_array(t) for t in self.graph.initializer
        }
        self.nodes = []
        for node in self.graph.node:
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            if node.op_type == "Constant":
                self.constants[node.output[0]] = numpy_helper.to_array(attrs["value"])
            else:
                self.nodes.append((node, attrs))
        self.input_name = self.graph.input[0].name
        self.output_name = self.graph.output[0].name

    def input_spec(self) -> tf.TensorSpec:
        dims = [
            d.dim_value if d.dim_value > 0 else None
            for d in self.graph.input[0].type.tensor_type.shape.dim
        ]
        return tf.TensorSpec([dims[i] for i in TO_NHWC], tf.float32, name="x")

    # ── Value access ────────────────────────────────────────────────────────

    def _const(self, name: str) -> np.ndarray:
        if name not in self.constants:
            raise NotImplementedError(f"'{name}' must be a constant")
        return self.constants[name]

    def _native(self, name: str):
        """The tensor in its original ONNX layout."""
        if name in self.constants:
            return tf.constant(self.constants[name])
        value = self.values[name]
        return tf.transpose(value, TO_NCHW) if name in self.nhwc else value

    def _nhwc(self, name: str):
        if name in self.constants:
            return tf.constant(self.constants[name].transpose(TO_NHWC))
        value = self.values[name]
        return value if name in self.nhwc else tf.transpose(value, TO_NHWC)

    def _rank(self, name: str) -> int:
        value = self.constants.get(name)
        return value.ndim if value is not None else self.values[name].shape.rank

    # ── Execution ───────────────────────────────────────────────────────────

    def __call__(self, x):
        self.values = {self.input_name: x}
        self.nhwc = {self.input_name}
        for node, attrs in self.nodes:
            result, is_nhwc = self._run(node, attrs)
            self.values[node.output[0]] = result
            if is_nhwc:
                self.nhwc.add(node.output[0])
        return self._native(self.output_name)

    def _run(self, node, attrs):
        """Returns (tensor, whether it is stored as NHWC)."""
        op = node.op_type
        inputs = list(node.input)
        first = inputs[0]

        if op in ("Conv", "ConvTranspose"):
            return self._conv(op, inputs, attrs), True

        if op == "BatchNormalization":
            scale, offset, mean, variance = (self._const(n) for n in inputs[1:5])
            return tf.nn.batch_normalization(
                self._nhwc(first), mean, variance, offset, scale, attrs["epsilon"]
            ), True

        if op in ("AveragePool", "MaxPool"):
            if any(attrs.get("pads", [])) or attrs.get("ceil_mode", 0):
                raise NotImplementedError(f"{op} with padding or ceil_mode")
            pool = tf.nn.avg_pool2d if op == "AveragePool" else tf.nn.max_pool2d
            return pool(
                self._nhwc(first), attrs["kernel_shape"], attrs["strides"], "VALID"
            ), True

        if op == "GlobalAveragePool":
            return tf.reduce_mean(self._nhwc(first), axis=(1, 2), keepdims=True), True

        if op == "Resize":
            return self._resize(inputs, attrs), True

        if op in ELEMENTWISE:
            # Stay in NHWC if every operand is a feature map or a single value
            stored = any(n in self.nhwc for n in inputs)
            scalar = [n in self.constants and self.constants[n].size == 1 for n in inputs]
            if stored and all(s or self._rank(n) == 4 for n, s in zip(inputs, scalar)):
                args = [
                    tf.constant(self.constants[n].reshape(())) if s else self._nhwc(n)
                    for n, s in zip(inputs, scalar)
                ]
                return ELEMENTWISE[op](*args), True
            return ELEMENTWISE[op](*(self._native(n) for n in inputs)), False

        # Layout-independent ops
        stored = first in self.nhwc
        if op in UNARY:
            return UNARY[op](self._raw(first)), stored
        if op == "HardSigmoid":
            x = self._raw(first) * attrs.get("alpha", 0.2) + attrs.get("beta", 0.5)
            return tf.clip_by_value(x, 0.0, 1.0), stored
        if op == "Clip":
            x = self._raw(first)
            if len(inputs) > 1 and inputs[1]:
                x = tf.maximum(x, self._const(inputs[1]).reshape(()))
            if len(inputs) > 2 and inputs[2]:
                x = tf.minimum(x, self._const(inputs[2]).reshape(()))
            return x, stored
        if op == "Cast":
            return tf.cast(
                self._raw(first), onnx.helper.tensor_dtype_to_np_dtype(attrs["to"])
            ), stored

        if op == "Concat":
            axis = attrs["axis"]
            if any(n in self.nhwc for n in inputs):
                return tf.concat(
                    [self._nhwc(n) for n in inputs], NHWC_AXIS[axis % 4]
                ), True
            return tf.concat([self._native(n) for n in inputs], axis), False

        # Everything below works on the original ONNX layout
        x = self._native(first)
        if op == "MatMul":
            return tf.matmul(x, self._native(inputs[1])), False
        if op == "Transpose":
            return tf.transpose(x, attrs["perm"]), False
        if op == "Squeeze":
            return tf.squeeze(x, attrs["axes"]), False
        if op == "Shape":
            return tf.shape(x, out_type=tf.int64), False
        if op == "Softmax":
            # Before opset 13 Softmax flattens from `axis`; same thing on the last axis
            if attrs.get("axis", 1) not in (-1, x.shape.rank - 1):
                raise NotImplementedError("Softmax on an axis other than the last")
            return tf.nn.softmax(x, axis=-1), False
        if op == "ReduceMean":
            return tf.reduce_mean(
                x, attrs["axes"], keepdims=bool(attrs.get("keepdims", 1))
            ), False
        if op == "Slice":
            return self._slice(x, inputs), False
        if op == "Reshape":
            return self._reshape(x, inputs[1]), False

        raise NotImplementedError(f"Unsupported ONNX operator: {op}")

    def _raw(self, name: str):
        """The tensor in whichever layout it is stored."""
        return self.values[name] if name in self.values else self._native(name)

    # ── Individual operators ────────────────────────────────────────────────

    def _conv(self, op: str, inputs: list[str], attrs: dict):
        x = self._nhwc(inputs[0])
        kernel = self._const(inputs[1])
        strides = list(attrs.get("strides", [1, 1]))
        top, left, bottom, right = attrs.get("pads", [0, 0, 0, 0])
        group = attrs.get("group", 1)
        if list(attrs.get("dilations", [1, 1])) != [1, 1]:
            raise NotImplementedError("Dilated convolution")

        if op == "ConvTranspose":
            if group != 1 or any((top, left, bottom, right)) or any(
                attrs.get("output_padding", [])
            ):
                raise NotImplementedError("Grouped or padded ConvTranspose")
            shape = tf.shape(x)
            out_h = (shape[1] - 1) * strides[0] + kernel.shape[2]
            out_w = (shape[2] - 1) * strides[1] + kernel.shape[3]
            y = tf.nn.conv2d_transpose(
                x,
                kernel.transpose(2, 3, 1, 0),
                tf.stack([shape[0], out_h, out_w, kernel.shape[1]]),
                strides,
                "VALID",
            )
        else:
            padding = [[0, 0], [top, bottom], [left, right], [0, 0]]
            if group == 1:
                y = tf.nn.conv2d(x, kernel.transpose(2, 3, 1, 0), strides, padding)
            elif group == kernel.shape[0] and kernel.shape[1] == 1 and group == x.shape[-1]:
                depthwise = kernel.transpose(2, 3, 0, 1)
                if strides[0] == strides[1]:
                    y = tf.nn.depthwise_conv2d(x, depthwise, [1, *strides, 1], padding)
                else:
                    # TensorFlow needs equal strides here, so convolve with
                    # stride 1 and keep every n-th row and column
                    y = tf.nn.depthwise_conv2d(x, depthwise, [1, 1, 1, 1], padding)
                    y = y[:, :: strides[0], :: strides[1], :]
            else:
                raise NotImplementedError("Grouped convolution that isn't depthwise")

        if len(inputs) > 2 and inputs[2]:
            y = tf.nn.bias_add(y, self._const(inputs[2]))
        return y

    def _resize(self, inputs: list[str], attrs: dict):
        mode = (
            attrs.get("mode"),
            attrs.get("coordinate_transformation_mode"),
            attrs.get("nearest_mode"),
        )
        if mode != (b"nearest", b"asymmetric", b"floor") or len(inputs) != 3:
            raise NotImplementedError(f"Resize {mode}")
        n, c, h, w = self._const(inputs[2])
        if n != 1 or c != 1 or h != int(h) or w != int(w):
            raise NotImplementedError("Resize by a non-integer scale")
        x = self._nhwc(inputs[0])
        return tf.raw_ops.ResizeNearestNeighbor(
            images=x, size=tf.shape(x)[1:3] * [int(h), int(w)]
        )

    def _slice(self, x, inputs: list[str]):
        starts, ends = (self._const(n).tolist() for n in inputs[1:3])
        axes = self._const(inputs[3]).tolist() if len(inputs) > 3 else range(len(starts))
        steps = self._const(inputs[4]).tolist() if len(inputs) > 4 else [1] * len(starts)
        index = [slice(None)] * x.shape.rank
        for start, end, axis, step in zip(starts, ends, axes, steps):
            if step < 1:
                raise NotImplementedError("Slice with a negative step")
            # ONNX uses huge values to mean "to the end"
            index[axis] = slice(start, None if end >= 2**31 - 1 else end, step)
        return x[tuple(index)]

    def _reshape(self, x, shape_name: str):
        # In ONNX a 0 means "copy this dimension from the input". That holds for
        # shapes computed at run time too.
        source = tf.shape(x, out_type=tf.int64)
        if shape_name in self.constants:
            shape = [
                source[i] if d == 0 else d
                for i, d in enumerate(self.constants[shape_name].tolist())
            ]
        else:
            target = self._native(shape_name)
            shape = [
                tf.where(target[i] == 0, source[i], target[i])
                if i < x.shape.rank
                else target[i]
                for i in range(target.shape[0])
            ]
        return tf.reshape(x, tf.stack([tf.cast(d, tf.int64) for d in shape]))


def convert(onnx_path: Path, output_dir: Path) -> None:
    graph = OnnxGraph(onnx.load(str(onnx_path)))
    function = tf.function(graph, input_signature=[graph.input_spec()])
    module = tf.Module()
    module.serve = function
    tf.saved_model.save(
        module, str(output_dir), signatures=function.get_concrete_function()
    )


def verify(onnx_path: Path, saved_model: Path, kind: str) -> float:
    """Largest absolute output difference between onnxruntime and TensorFlow."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    loaded = tf.saved_model.load(str(saved_model))
    signature = loaded.signatures["serving_default"]
    rng = np.random.default_rng(0)
    worst = 0.0
    for shape in VERIFY_SHAPES[kind]:
        x = rng.uniform(-1, 1, shape).astype(np.float32)
        expected = session.run(
            None, {session.get_inputs()[0].name: x.transpose(TO_NCHW)}
        )[0]
        actual = next(iter(signature(x=tf.constant(x)).values())).numpy()
        if expected.shape != actual.shape:
            raise ValueError(f"Shape mismatch: {expected.shape} vs {actual.shape}")
        worst = max(worst, float(np.abs(expected - actual).max()))
    return worst


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert PP-OCR ONNX models to TensorFlow SavedModels"
    )
    parser.add_argument("--lang", default="japan", help="Model subfolder (default: japan)")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--onnx-dir", type=Path, default=ROOT / "onnx_models")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "tf_models")
    args = parser.parse_args()

    failed = []
    for kind in args.models:
        source = args.onnx_dir / args.lang / f"{kind}.onnx"
        target = args.output_dir / args.lang / kind
        try:
            convert(source, target)
            difference = verify(source, target, kind)
        except Exception as exc:
            print(f"{kind}: FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
            failed.append(kind)
            continue
        ok = difference <= TOLERANCE
        print(f"{kind}: {target}  max difference {difference:.1e}  {'OK' if ok else 'TOO LARGE'}")
        if not ok:
            failed.append(kind)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
