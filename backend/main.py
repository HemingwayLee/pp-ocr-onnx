import logging
import os
from contextlib import asynccontextmanager
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from ocr_service import OCRService
from onnx_ocr_service import OnnxOCRService

logger = logging.getLogger("uvicorn.error")
ocr_service: OCRService
onnx_ocr_service: OnnxOCRService | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global ocr_service, onnx_ocr_service
    lang = os.getenv("OCR_LANG", "en")

    logger.info("Initialising OCRService (lang=%s) …", lang)
    ocr_service = OCRService(lang=lang)
    logger.info("Warming up PaddleOCR models …")
    dummy = np.zeros((64, 256, 3), dtype=np.uint8)
    ocr_service.run_ocr(dummy)
    logger.info("PaddleOCR models ready.")

    onnx_lang = os.getenv("ONNX_LANG", "japan")
    try:
        logger.info("Initialising OnnxOCRService (lang=%s) …", onnx_lang)
        onnx_ocr_service = OnnxOCRService(lang=onnx_lang)
        logger.info("ONNX models ready.")
    except Exception as exc:
        logger.warning("OnnxOCRService failed to load — ONNX endpoints will return 503: %s", exc)

    yield


app = FastAPI(title="PaddleOCR Demo API", version="1.0.0", lifespan=lifespan)

# CORS_ORIGINS env var lets you override allowed origins at deploy time.
# Defaults to localhost:3000 (Vite dev server).
_raw_origins = os.getenv("CORS_ORIGINS", "http://localhost:3000")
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


@app.post("/api/ocr")
async def ocr(file: UploadFile = File(...)) -> dict[str, Any]:
    """Text recognition — returns list of detected texts with confidence scores."""
    img = await _decode_image(file)
    texts = ocr_service.run_ocr(img)
    return {"texts": texts}


@app.post("/api/segm")
async def segm(file: UploadFile = File(...)) -> dict[str, Any]:
    """Text detection — returns bounding boxes and annotated image (base64 JPEG)."""
    img = await _decode_image(file)
    return ocr_service.run_segm(img)


@app.post("/api/segm-ocr")
async def segm_ocr(file: UploadFile = File(...)) -> dict[str, Any]:
    """Text detection + recognition — returns texts, boxes, and annotated image."""
    img = await _decode_image(file)
    return ocr_service.run_segm_ocr(img)


def _require_onnx() -> OnnxOCRService:
    if onnx_ocr_service is None:
        raise HTTPException(status_code=503, detail="ONNX/TF models not available")
    return onnx_ocr_service


@app.post("/api/onnx/segm")
async def onnx_segm(file: UploadFile = File(...)) -> dict[str, Any]:
    """ONNX/TF text detection — returns bounding boxes and annotated image."""
    img = await _decode_image(file)
    return _require_onnx().run_segm(img)


@app.post("/api/onnx/segm-ocr")
async def onnx_segm_ocr(file: UploadFile = File(...)) -> dict[str, Any]:
    """ONNX/TF detection + recognition — returns texts, boxes, and annotated image."""
    img = await _decode_image(file)
    return _require_onnx().run_segm_ocr(img)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
