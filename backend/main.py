import logging
import os
from contextlib import asynccontextmanager
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from onnx_ocr_service import OnnxOCRService
from tf_ocr_service import TFOCRService

logger = logging.getLogger("uvicorn.error")
tf_ocr_service: TFOCRService
onnx_ocr_service: OnnxOCRService | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global tf_ocr_service, onnx_ocr_service

    lang = os.getenv("OCR_LANG", "japan")
    logger.info("Loading TensorFlow models (lang=%s) …", lang)
    tf_ocr_service = TFOCRService(lang=lang)
    # The first call is slow while TensorFlow optimizes the graphs
    tf_ocr_service.warm_up()
    logger.info("TensorFlow models ready.")

    onnx_lang = os.getenv("ONNX_LANG", lang)
    try:
        logger.info("Loading ONNX models (lang=%s) …", onnx_lang)
        onnx_ocr_service = OnnxOCRService(lang=onnx_lang)
        logger.info("ONNX models ready.")
    except Exception as exc:
        logger.warning("OnnxOCRService failed to load — ONNX endpoints will return 503: %s", exc)

    yield


app = FastAPI(title="PP-OCR Demo API", version="2.0.0", lifespan=lifespan)

# CORS_ORIGINS env var lets you override allowed origins at deploy time.
# Defaults to localhost:3333 (Vite dev server).
_raw_origins = os.getenv("CORS_ORIGINS", "http://localhost:3333")
_origins = [o.strip() for o in _raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def _decode_image(file: UploadFile) -> np.ndarray:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    data = await file.read()
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode image")
    return img


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/engines")
async def engines() -> dict[str, dict[str, Any]]:
    """Which OCR engines can be used, and the language each one reads."""
    return {
        "tensorflow": {"available": True, "lang": tf_ocr_service.lang},
        "onnx": {
            "available": onnx_ocr_service is not None,
            "lang": onnx_ocr_service.lang if onnx_ocr_service else None,
        },
    }


@app.post("/api/ocr")
async def ocr(file: UploadFile = File(...)) -> dict[str, Any]:
    """Text recognition — returns list of detected texts with confidence scores."""
    img = await _decode_image(file)
    texts = tf_ocr_service.run_ocr(img)
    return {"texts": texts}


@app.post("/api/segm")
async def segm(file: UploadFile = File(...), annotate: bool = True) -> dict[str, Any]:
    """Text detection — returns bounding boxes and annotated image (base64 JPEG)."""
    img = await _decode_image(file)
    return tf_ocr_service.run_segm(img, annotate=annotate)


@app.post("/api/segm-ocr")
async def segm_ocr(file: UploadFile = File(...), annotate: bool = True) -> dict[str, Any]:
    """Text detection + recognition — returns texts, boxes, and annotated image."""
    img = await _decode_image(file)
    return tf_ocr_service.run_segm_ocr(img, annotate=annotate)


def _require_onnx() -> OnnxOCRService:
    if onnx_ocr_service is None:
        raise HTTPException(status_code=503, detail="ONNX models not available")
    return onnx_ocr_service


@app.post("/api/onnx/segm")
async def onnx_segm(file: UploadFile = File(...), annotate: bool = True) -> dict[str, Any]:
    """ONNX text detection — returns bounding boxes and annotated image."""
    img = await _decode_image(file)
    return _require_onnx().run_segm(img, annotate=annotate)


@app.post("/api/onnx/segm-ocr")
async def onnx_segm_ocr(file: UploadFile = File(...), annotate: bool = True) -> dict[str, Any]:
    """ONNX detection + recognition — returns texts, boxes, and annotated image."""
    img = await _decode_image(file)
    return _require_onnx().run_segm_ocr(img, annotate=annotate)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8123, reload=True)
