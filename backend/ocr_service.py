import base64
import io
from typing import Any

import cv2
import numpy as np
from paddleocr import PaddleOCR
from PIL import Image, ImageDraw, ImageFont


class OCRService:
    def __init__(self, lang: str = "en"):
        # Single instance handles all three modes
        self._ocr = PaddleOCR(use_angle_cls=True, lang=lang)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _to_np(self, image: np.ndarray) -> np.ndarray:
        return image

    def _np_to_base64(self, img_bgr: np.ndarray) -> str:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=92)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def _draw_boxes_and_text(
        self,
        img_bgr: np.ndarray,
        items: list[dict[str, Any]],
        draw_text: bool = True,
    ) -> np.ndarray:
        """Draw polygon boxes (and optional text labels) onto a BGR image."""
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        draw = ImageDraw.Draw(pil_img)

        try:
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 18)
        except Exception:
            font = ImageFont.load_default()

        for item in items:
            pts = [(int(p[0]), int(p[1])) for p in item["box"]]
            for i in range(len(pts)):
                draw.line([pts[i], pts[(i + 1) % len(pts)]], fill=(0, 220, 80), width=2)

            if draw_text and item.get("text"):
                label = f"{item['text']} ({item['confidence']:.2f})"
                x, y = pts[0]
                draw.rectangle([x, max(0, y - 22), x + len(label) * 10, y], fill=(0, 220, 80))
                draw.text((x, max(0, y - 22)), label, fill=(0, 0, 0), font=font)

        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    # ------------------------------------------------------------------
    # API 1 — OCR (text recognition, full pipeline, return text only)
    # ------------------------------------------------------------------

    def run_ocr(self, image: np.ndarray) -> list[dict[str, Any]]:
        result = self._ocr.ocr(image, cls=True)
        texts: list[dict[str, Any]] = []
        if result and result[0]:
            for line in result[0]:
                box, (text, conf) = line
                texts.append({"text": text, "confidence": round(float(conf), 4)})
        return texts

    # ------------------------------------------------------------------
    # API 2 — Segm (text detection only, return annotated image)
    # ------------------------------------------------------------------

    def run_segm(self, image: np.ndarray) -> dict[str, Any]:
        result = self._ocr.ocr(image, det=True, rec=False, cls=False)
        boxes: list[list[list[float]]] = []
        items: list[dict[str, Any]] = []

        if result and result[0]:
            for box in result[0]:
                boxes.append(box)
                items.append({"box": box, "text": None, "confidence": 1.0})

        annotated = self._draw_boxes_and_text(image, items, draw_text=False)
        return {
            "count": len(boxes),
            "boxes": boxes,
            "annotated_image": self._np_to_base64(annotated),
        }

    # ------------------------------------------------------------------
    # API 3 — Segm + OCR (detection + recognition, return annotated image + texts)
    # ------------------------------------------------------------------

    def run_segm_ocr(self, image: np.ndarray) -> dict[str, Any]:
        result = self._ocr.ocr(image, cls=True)
        items: list[dict[str, Any]] = []

        if result and result[0]:
            for line in result[0]:
                box, (text, conf) = line
                items.append({
                    "box": box,
                    "text": text,
                    "confidence": round(float(conf), 4),
                })

        annotated = self._draw_boxes_and_text(image, items, draw_text=True)
        return {
            "count": len(items),
            "results": items,
            "annotated_image": self._np_to_base64(annotated),
        }
