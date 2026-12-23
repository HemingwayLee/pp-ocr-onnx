"""
PP-OCR pipeline: everything around the neural networks.

    detect text boxes -> crop each line -> fix upside-down lines -> read text

The three networks (det, cls, rec) are run by a subclass through `_infer`, so
the TensorFlow and ONNX backends share all pre- and post-processing. The
constants follow the PaddleOCR 2.x defaults the models were trained and tuned
with, including BGR (not RGB) channel order.
"""

from __future__ import annotations

import base64
import io
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DICT_DIR = Path(__file__).parent / "dicts"

# Fonts that cover Japanese, for the labels drawn on annotated images
FONT_CANDIDATES = (
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
)
FONT_SIZE = 18


def load_characters(lang: str) -> list[str]:
    """Recognition vocabulary: CTC blank, the dictionary, then a space."""
    path = DICT_DIR / f"{lang}_dict.txt"
    if not path.exists():
        raise FileNotFoundError(f"No character dictionary for '{lang}': {path}")
    # Not splitlines(): it would also split on characters inside a dictionary
    lines = path.read_text(encoding="utf-8").rstrip("\n").split("\n")
    return ["", *lines, " "]


def _load_font() -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for path in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, FONT_SIZE)
        except OSError:
            continue
    return ImageFont.load_default(FONT_SIZE)


class OCRPipeline(ABC):
    BOX_COLOR = (0, 220, 80)
    TEXT_COLOR = (0, 0, 0)

    # Detection
    DET_SIZE = 960          # the exported models only accept 960 x 960
    DET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    DET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    DET_THRESH = 0.3        # pixel probability that counts as text
    DET_BOX_THRESH = 0.6    # minimum mean probability inside a box
    DET_UNCLIP = 1.5        # how far to grow the shrunken DB regions
    DET_MIN_SIZE = 3        # minimum box side, in model-input pixels
    DET_MAX_CANDIDATES = 1000

    # Angle classification
    CLS_HEIGHT, CLS_WIDTH = 48, 192
    CLS_THRESH = 0.9        # only rotate when at least this confident

    # Recognition
    REC_HEIGHT = 48         # the exported model only accepts height 48
    REC_MIN_WIDTH = 320
    REC_MIN_CONFIDENCE = 0.5

    BATCH_SIZE = 6

    def __init__(self, lang: str) -> None:
        self.lang = lang
        self._chars = load_characters(lang)
        self._font = _load_font()

    @abstractmethod
    def _infer(self, kind: str, batch: np.ndarray) -> np.ndarray:
        """Run the `det`, `cls` or `rec` network on an NHWC float32 batch."""

    # ── Detection ───────────────────────────────────────────────────────────

    def _detect(self, image: np.ndarray) -> list[np.ndarray]:
        """Text boxes as 4 x 2 arrays (clockwise from top-left), reading order."""
        height, width = image.shape[:2]
        # Shrink large images, then pad to the fixed input size. Padding keeps
        # the aspect ratio, and the origin stays at the top-left.
        scale = min(self.DET_SIZE / max(height, width), 1.0)
        new_w = max(round(width * scale), 1)
        new_h = max(round(height * scale), 1)
        resized = cv2.resize(image, (new_w, new_h)).astype(np.float32) / 255.0
        batch = np.zeros((1, self.DET_SIZE, self.DET_SIZE, 3), dtype=np.float32)
        batch[0, :new_h, :new_w] = (resized - self.DET_MEAN) / self.DET_STD

        prob = self._infer("det", batch)[0, 0, :new_h, :new_w]
        boxes = self._boxes_from_map(prob)
        for box in boxes:
            box[:, 0] = np.clip(np.round(box[:, 0] * width / new_w), 0, width - 1)
            box[:, 1] = np.clip(np.round(box[:, 1] * height / new_h), 0, height - 1)
        return self._reading_order(boxes)

    def _boxes_from_map(self, prob: np.ndarray) -> list[np.ndarray]:
        """DB post-processing: probability map -> rotated boxes."""
        binary = (prob > self.DET_THRESH).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for contour in contours[: self.DET_MAX_CANDIDATES]:
            center, (w, h), angle = cv2.minAreaRect(contour)
            if min(w, h) < self.DET_MIN_SIZE:
                continue
            if self._box_score(prob, cv2.boxPoints((center, (w, h), angle))) < self.DET_BOX_THRESH:
                continue
            # DB is trained on shrunken regions; push every side back out
            grow = 2 * (w * h * self.DET_UNCLIP / (2 * (w + h)))
            boxes.append(
                self._order_corners(cv2.boxPoints((center, (w + grow, h + grow), angle)))
            )
        return boxes

    @staticmethod
    def _box_score(prob: np.ndarray, box: np.ndarray) -> float:
        """Mean text probability inside the box."""
        height, width = prob.shape
        x0, y0 = np.floor(box.min(axis=0)).astype(int)
        x1, y1 = np.ceil(box.max(axis=0)).astype(int)
        x0, x1 = np.clip([x0, x1], 0, width - 1)
        y0, y1 = np.clip([y0, y1], 0, height - 1)
        mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.uint8)
        cv2.fillPoly(mask, [(box - [x0, y0]).astype(np.int32)], 1)
        return cv2.mean(prob[y0 : y1 + 1, x0 : x1 + 1], mask)[0]

    @staticmethod
    def _order_corners(box: np.ndarray) -> np.ndarray:
        """Order corners top-left, top-right, bottom-right, bottom-left."""
        by_x = box[np.argsort(box[:, 0], kind="stable")]
        left = by_x[:2][np.argsort(by_x[:2, 1], kind="stable")]
        right = by_x[2:][np.argsort(by_x[2:, 1], kind="stable")]
        return np.array([left[0], right[0], right[1], left[1]], dtype=np.float32)

    @staticmethod
    def _reading_order(boxes: list[np.ndarray]) -> list[np.ndarray]:
        """Top to bottom; left to right within a line (tops within 10 px)."""
        boxes = sorted(boxes, key=lambda b: (b[0][1], b[0][0]))
        for i in range(1, len(boxes)):
            j = i
            while (
                j > 0
                and abs(boxes[j][0][1] - boxes[j - 1][0][1]) < 10
                and boxes[j][0][0] < boxes[j - 1][0][0]
            ):
                boxes[j - 1], boxes[j] = boxes[j], boxes[j - 1]
                j -= 1
        return boxes

    # ── Cropping and angle classification ───────────────────────────────────

    @staticmethod
    def _crop(image: np.ndarray, box: np.ndarray) -> np.ndarray:
        """Straighten a box into an upright crop; turn vertical text sideways."""
        tl, tr, br, bl = box
        w = max(int(max(np.linalg.norm(tl - tr), np.linalg.norm(bl - br))), 1)
        h = max(int(max(np.linalg.norm(tl - bl), np.linalg.norm(tr - br))), 1)
        target = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(box.astype(np.float32), target)
        crop = cv2.warpPerspective(
            image, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
        return np.rot90(crop) if h / w >= 1.5 else crop

    @staticmethod
    def _line_batch(crops: list[np.ndarray], height: int, width: int) -> np.ndarray:
        """Scale crops to `height`, normalize to [-1, 1], right-pad to `width`."""
        batch = np.zeros((len(crops), height, width, 3), dtype=np.float32)
        for row, crop in zip(batch, crops):
            h, w = crop.shape[:2]
            new_w = min(int(np.ceil(height * w / h)), width)
            resized = cv2.resize(crop, (new_w, height)).astype(np.float32)
            row[:, :new_w] = resized / 127.5 - 1.0
        return batch

    def _fix_upside_down(self, crops: list[np.ndarray]) -> list[np.ndarray]:
        fixed = []
        for start in range(0, len(crops), self.BATCH_SIZE):
            chunk = crops[start : start + self.BATCH_SIZE]
            probs = self._infer(
                "cls", self._line_batch(chunk, self.CLS_HEIGHT, self.CLS_WIDTH)
            )
            for crop, (_, flipped) in zip(chunk, probs):
                if flipped > self.CLS_THRESH:
                    crop = cv2.rotate(crop, cv2.ROTATE_180)
                fixed.append(crop)
        return fixed

    # ── Recognition ─────────────────────────────────────────────────────────

    def _recognize(self, crops: list[np.ndarray]) -> list[tuple[str, float]]:
        results: list[tuple[str, float]] = [("", 0.0)] * len(crops)
        ratios = [crop.shape[1] / crop.shape[0] for crop in crops]
        # Batch lines of similar length together to minimize padding
        order = np.argsort(ratios, kind="stable").tolist()
        for start in range(0, len(order), self.BATCH_SIZE):
            chunk = order[start : start + self.BATCH_SIZE]
            width = max(int(self.REC_HEIGHT * ratios[chunk[-1]]), self.REC_MIN_WIDTH)
            probs = self._infer(
                "rec", self._line_batch([crops[i] for i in chunk], self.REC_HEIGHT, width)
            )
            for i, steps in zip(chunk, probs):
                results[i] = self._ctc_decode(steps)
        return results

    def _ctc_decode(self, steps: np.ndarray) -> tuple[str, float]:
        """Greedy CTC: best class per step, merge repeats, drop blanks (0)."""
        best = steps.argmax(axis=-1)
        keep = best != 0
        keep[1:] &= best[1:] != best[:-1]
        if not keep.any():
            return "", 0.0
        text = "".join(self._chars[i] for i in best[keep])
        return text, float(steps.max(axis=-1)[keep].mean())

    def _read(self, image: np.ndarray) -> tuple[list[dict[str, Any]], int]:
        """Full pipeline: the readable lines, and how many were too unclear."""
        boxes = self._detect(image)
        if not boxes:
            return [], 0
        crops = self._fix_upside_down([self._crop(image, box) for box in boxes])
        items = [
            {"box": box.tolist(), "text": text, "confidence": round(confidence, 4)}
            for box, (text, confidence) in zip(boxes, self._recognize(crops))
            if confidence >= self.REC_MIN_CONFIDENCE
        ]
        return items, len(boxes) - len(items)

    # ── Annotated image ─────────────────────────────────────────────────────

    def _annotate(self, image: np.ndarray, items: list[dict[str, Any]]) -> str:
        """Draw boxes and any text labels; returns a base64 JPEG."""
        canvas = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(canvas)
        for item in items:
            points = [(int(x), int(y)) for x, y in item["box"]]
            draw.line([*points, points[0]], fill=self.BOX_COLOR, width=2)
            if item.get("text"):
                label = f"{item['text']} ({item['confidence']:.2f})"
                position = (points[0][0], max(0, points[0][1] - FONT_SIZE - 4))
                draw.rectangle(
                    draw.textbbox(position, label, font=self._font), fill=self.BOX_COLOR
                )
                draw.text(position, label, fill=self.TEXT_COLOR, font=self._font)
        buffer = io.BytesIO()
        canvas.save(buffer, format="JPEG", quality=92)
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    # ── Public API ──────────────────────────────────────────────────────────

    def run_ocr(self, image: np.ndarray) -> list[dict[str, Any]]:
        """Detection + recognition; returns texts only."""
        return [
            {"text": item["text"], "confidence": item["confidence"]}
            for item in self._read(image)[0]
        ]

    def run_segm(self, image: np.ndarray, annotate: bool = True) -> dict[str, Any]:
        """Detection only; returns boxes and, optionally, an annotated image."""
        start = time.perf_counter()
        boxes = [box.tolist() for box in self._detect(image)]
        elapsed_ms = round((time.perf_counter() - start) * 1000)
        return {
            "count": len(boxes),
            "boxes": boxes,
            "elapsed_ms": elapsed_ms,
            "annotated_image": (
                self._annotate(image, [{"box": b} for b in boxes]) if annotate else None
            ),
        }

    def run_segm_ocr(self, image: np.ndarray, annotate: bool = True) -> dict[str, Any]:
        """Detection + recognition; returns texts, boxes and, optionally, an
        annotated image. `hidden_count` is the number of detected lines left out
        because their confidence was below REC_MIN_CONFIDENCE."""
        start = time.perf_counter()
        items, hidden_count = self._read(image)
        elapsed_ms = round((time.perf_counter() - start) * 1000)
        return {
            "count": len(items),
            "results": items,
            "hidden_count": hidden_count,
            "elapsed_ms": elapsed_ms,
            "annotated_image": self._annotate(image, items) if annotate else None,
        }
