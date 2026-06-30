"""
ONNX-runtime OCR service using PaddleOCR ONNX models.

Model discovery order:
  <project_root>/onnx_models/<lang>/{det,rec}.onnx

Character dictionary:
  Loaded from the installed paddleocr package (ppocr/utils/dict/<lang>_dict.txt).
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ONNX_MODELS_DIR = Path(__file__).parent.parent / "onnx_models"


# ---------------------------------------------------------------------------
# ONNX model wrapper
# ---------------------------------------------------------------------------

class _OnnxModel:
    def __init__(self, onnx_path: Path) -> None:
        import onnxruntime as ort
        self._session = ort.InferenceSession(str(onnx_path))
        self._input_name = self._session.get_inputs()[0].name

    def run(self, x: np.ndarray) -> np.ndarray:
        return self._session.run(None, {self._input_name: x})[0]


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------

class OnnxOCRService:
    """
    Text detection (det) + recognition (rec) via TensorFlow-backed ONNX models.

    Detection uses the DB (Differentiable Binarization) algorithm.
    Recognition uses a CRNN head with CTC decoding.
    """

    # --- Detection hyper-parameters ---
    _DET_MAX_SIDE = 960
    _DET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    _DET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    _DET_THRESH     = 0.3   # probability map binarisation threshold
    _DET_BOX_THRESH = 0.5   # discard boxes whose mean score is below this
    _DET_UNCLIP     = 1.5   # Vatti clip expansion ratio
    _DET_MIN_SIZE   = 3     # minimum box side (inference pixels)

    # --- Recognition hyper-parameters ---
    _REC_HEIGHT = 32
    _REC_MEAN   = 0.5
    _REC_STD    = 0.5

    def __init__(self, lang: str = "japan", models_dir: Path | None = None) -> None:
        self._lang = lang
        base = (models_dir or ONNX_MODELS_DIR) / lang

        print(f"[OnnxOCRService] Loading {lang} ONNX models …")
        self._det = _OnnxModel(base / "det.onnx")
        self._rec = _OnnxModel(base / "rec.onnx")
        self._chars = self._load_char_dict(lang)
        print(f"[OnnxOCRService] Ready. Vocab size: {len(self._chars)}")

    # ------------------------------------------------------------------
    # Character dictionary
    # ------------------------------------------------------------------

    def _load_char_dict(self, lang: str) -> list[str]:
        """
        Returns a list where index 0 is the CTC blank token and indices 1…N
        are the printable characters from the language dictionary.
        """
        dict_path: Path | None = None

        # Try PaddleOCR package installation
        try:
            import paddleocr
            candidate = (
                Path(paddleocr.__file__).parent
                / "ppocr" / "utils" / "dict"
                / f"{lang}_dict.txt"
            )
            if candidate.exists():
                dict_path = candidate
        except Exception:
            pass

        if dict_path is None:
            raise FileNotFoundError(
                f"Character dictionary for lang='{lang}' not found. "
                "Ensure paddleocr is installed or place the dict file at "
                f"<paddleocr_pkg>/ppocr/utils/dict/{lang}_dict.txt."
            )

        chars = dict_path.read_text(encoding="utf-8").splitlines()
        return [""] + chars  # index 0 = CTC blank

    # ------------------------------------------------------------------
    # Detection — pre/post-processing
    # ------------------------------------------------------------------

    def _preprocess_det(
        self, img_bgr: np.ndarray
    ) -> tuple[np.ndarray, tuple[int, int], tuple[int, int]]:
        """Returns (NCHW tensor, (orig_h, orig_w), (infer_h, infer_w))."""
        h, w = img_bgr.shape[:2]
        ratio = min(self._DET_MAX_SIDE / max(h, w), 1.0)
        new_h = max(int(round(h * ratio / 32) * 32), 32)
        new_w = max(int(round(w * ratio / 32) * 32), 32)

        resized = cv2.resize(img_bgr, (new_w, new_h))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        normalized = (rgb - self._DET_MEAN) / self._DET_STD
        nchw = normalized.transpose(2, 0, 1)[np.newaxis].astype(np.float32)
        return nchw, (h, w), (new_h, new_w)

    def _postprocess_det(
        self,
        prob_map: np.ndarray,
        orig_shape: tuple[int, int],
        infer_shape: tuple[int, int],
    ) -> list[np.ndarray]:
        """
        DB decoder: probability map (already sigmoid-activated by the model)
        → list of 4-point polygon boxes in original image coordinates.
        """
        prob = prob_map[0, 0]  # (H_infer, W_infer), values in [0, 1]
        binary = (prob > self._DET_THRESH).astype(np.uint8)

        orig_h, orig_w = orig_shape
        inf_h,  inf_w  = infer_shape
        sx, sy = orig_w / inf_w, orig_h / inf_h

        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        boxes: list[np.ndarray] = []
        for cnt in contours:
            if cv2.contourArea(cnt) < self._DET_MIN_SIZE ** 2:
                continue

            rect = cv2.minAreaRect(cnt)
            box  = cv2.boxPoints(rect)           # 4 × 2, inference space

            if self._box_score(prob, box) < self._DET_BOX_THRESH:
                continue

            box = self._unclip(box)
            if box is None:
                continue

            box[:, 0] = np.clip(box[:, 0] * sx, 0, orig_w)
            box[:, 1] = np.clip(box[:, 1] * sy, 0, orig_h)
            boxes.append(box.astype(np.float32))

        return boxes

    def _box_score(self, prob: np.ndarray, box: np.ndarray) -> float:
        h, w = prob.shape
        mask = np.zeros_like(prob, dtype=np.uint8)
        pts  = box.round().astype(np.int32)
        pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
        cv2.fillPoly(mask, [pts], 1)
        vals = prob[mask == 1]
        return float(vals.mean()) if len(vals) else 0.0

    def _unclip(self, box: np.ndarray) -> np.ndarray | None:
        """Expand a 4-point box by _DET_UNCLIP using Shapely (preferred) or a
        simple centroid-scale fallback."""
        try:
            from shapely.geometry import Polygon
            poly = Polygon(box)
            if not poly.is_valid or poly.area == 0:
                return None
            distance = poly.area * self._DET_UNCLIP / poly.length
            expanded = poly.buffer(distance)
            if expanded.is_empty:
                return None
            coords = np.array(expanded.exterior.coords[:-1], dtype=np.float32)
            if len(coords) != 4:
                rect   = cv2.minAreaRect(coords)
                coords = cv2.boxPoints(rect)
            return coords
        except ImportError:
            # shapely not installed — fall back to centroid scaling
            center   = box.mean(axis=0)
            expanded = center + (box - center) * self._DET_UNCLIP
            return expanded.astype(np.float32)

    # ------------------------------------------------------------------
    # Recognition — pre/post-processing
    # ------------------------------------------------------------------

    def _crop_text_region(self, img_bgr: np.ndarray, box: np.ndarray) -> np.ndarray:
        """Perspective-transform the detected quadrilateral to a straight crop."""
        pts = box.astype(np.float32)
        s   = pts.sum(axis=1)
        d   = np.diff(pts, axis=1).ravel()
        tl  = pts[np.argmin(s)]
        br  = pts[np.argmax(s)]
        tr  = pts[np.argmin(d)]
        bl  = pts[np.argmax(d)]
        ordered = np.array([tl, tr, br, bl], dtype=np.float32)

        w = int(max(
            np.linalg.norm(ordered[0] - ordered[1]),
            np.linalg.norm(ordered[2] - ordered[3]),
        ))
        h = int(max(
            np.linalg.norm(ordered[0] - ordered[3]),
            np.linalg.norm(ordered[1] - ordered[2]),
        ))
        w, h = max(w, 1), max(h, 1)

        dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        M   = cv2.getPerspectiveTransform(ordered, dst)
        return cv2.warpPerspective(img_bgr, M, (w, h))

    def _preprocess_rec(self, crop_bgr: np.ndarray) -> np.ndarray:
        h, w   = crop_bgr.shape[:2]
        target_w = max(int(w * self._REC_HEIGHT / h), 1)
        resized  = cv2.resize(crop_bgr, (target_w, self._REC_HEIGHT))
        rgb      = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        norm     = (rgb - self._REC_MEAN) / self._REC_STD
        return norm.transpose(2, 0, 1)[np.newaxis].astype(np.float32)

    def _postprocess_rec(self, logits: np.ndarray) -> tuple[str, float]:
        """
        CTC greedy decode.
        The rec model outputs softmax probabilities: (1, T, vocab_size).
        Blank token is at index 0.
        """
        if logits.ndim == 3:
            logits = logits[0]          # (T, vocab_size)
        indices = logits.argmax(axis=-1)
        probs   = logits.max(axis=-1)

        chars: list[str] = []
        conf_vals: list[float] = []
        prev = None
        for idx, prob in zip(indices.tolist(), probs.tolist()):
            if idx != 0 and idx != prev and idx < len(self._chars):
                chars.append(self._chars[idx])
                conf_vals.append(float(prob))
            prev = idx

        text       = "".join(chars)
        confidence = float(np.mean(conf_vals)) if conf_vals else 0.0
        return text, confidence

    # ------------------------------------------------------------------
    # Shared drawing / encoding helpers
    # ------------------------------------------------------------------

    def _np_to_base64(self, img_bgr: np.ndarray) -> str:
        pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=92)
        return base64.b64encode(buf.getvalue()).decode()

    def _draw_boxes_and_text(
        self,
        img_bgr: np.ndarray,
        items: list[dict[str, Any]],
        draw_text: bool = True,
    ) -> np.ndarray:
        pil  = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 18)
        except Exception:
            font = ImageFont.load_default()

        color = (255, 100, 0)
        for item in items:
            pts = [(int(p[0]), int(p[1])) for p in item["box"]]
            for i in range(len(pts)):
                draw.line([pts[i], pts[(i + 1) % len(pts)]], fill=color, width=2)
            if draw_text and item.get("text"):
                label = f"{item['text']} ({item['confidence']:.2f})"
                x, y  = pts[0]
                draw.rectangle([x, max(0, y - 22), x + len(label) * 10, y], fill=color)
                draw.text((x, max(0, y - 22)), label, fill=(255, 255, 255), font=font)

        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    # ------------------------------------------------------------------
    # Public API — mirrors OCRService interface
    # ------------------------------------------------------------------

    def run_segm(self, image: np.ndarray) -> dict[str, Any]:
        """Text detection only — returns boxes and annotated image."""
        inp, orig_shape, infer_shape = self._preprocess_det(image)
        prob_map = self._det.run(inp)
        boxes    = self._postprocess_det(prob_map, orig_shape, infer_shape)

        items = [{"box": b.tolist(), "text": None, "confidence": 1.0} for b in boxes]
        return {
            "count": len(boxes),
            "boxes": [b.tolist() for b in boxes],
            "annotated_image": self._np_to_base64(
                self._draw_boxes_and_text(image, items, draw_text=False)
            ),
        }

    def run_segm_ocr(self, image: np.ndarray) -> dict[str, Any]:
        """Text detection + recognition — returns texts, boxes, and annotated image."""
        inp, orig_shape, infer_shape = self._preprocess_det(image)
        prob_map = self._det.run(inp)
        boxes    = self._postprocess_det(prob_map, orig_shape, infer_shape)

        items: list[dict[str, Any]] = []
        for box in boxes:
            crop = self._crop_text_region(image, box)
            if crop.size == 0:
                continue
            logits      = self._rec.run(self._preprocess_rec(crop))
            text, conf  = self._postprocess_rec(logits)
            items.append({
                "box":        box.tolist(),
                "text":       text,
                "confidence": round(conf, 4),
            })

        return {
            "count":          len(items),
            "results":        items,
            "annotated_image": self._np_to_base64(
                self._draw_boxes_and_text(image, items, draw_text=True)
            ),
        }
