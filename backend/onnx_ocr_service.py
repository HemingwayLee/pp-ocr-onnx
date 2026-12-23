"""OCR with ONNX Runtime, using onnx_models/<lang>/{det,cls,rec}.onnx."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort

from pipeline import OCRPipeline

ONNX_MODELS_DIR = Path(__file__).parent.parent / "onnx_models"


class OnnxOCRService(OCRPipeline):
    BOX_COLOR = (255, 100, 0)
    TEXT_COLOR = (255, 255, 255)

    def __init__(self, lang: str = "japan", models_dir: Path = ONNX_MODELS_DIR) -> None:
        super().__init__(lang)
        self._sessions = {
            kind: ort.InferenceSession(
                str(models_dir / lang / f"{kind}.onnx"),
                providers=["CPUExecutionProvider"],
            )
            for kind in ("det", "cls", "rec")
        }

    def _infer(self, kind: str, batch: np.ndarray) -> np.ndarray:
        session = self._sessions[kind]
        nchw = batch.transpose(0, 3, 1, 2)  # the ONNX models are channels-first
        return session.run(None, {session.get_inputs()[0].name: nchw})[0]
