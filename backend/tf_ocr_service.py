"""OCR with TensorFlow, using the SavedModels in tf_models/<lang>/{det,cls,rec}/."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf

from pipeline import OCRPipeline

TF_MODELS_DIR = Path(__file__).parent.parent / "tf_models"


class TFOCRService(OCRPipeline):
    def __init__(self, lang: str = "japan", models_dir: Path = TF_MODELS_DIR) -> None:
        super().__init__(lang)
        # Keep the loaded models: a signature doesn't keep its model alive
        self._models = {
            kind: tf.saved_model.load(str(models_dir / lang / kind))
            for kind in ("det", "cls", "rec")
        }

    def _infer(self, kind: str, batch: np.ndarray) -> np.ndarray:
        signature = self._models[kind].signatures["serving_default"]
        (output,) = signature(x=tf.constant(batch)).values()
        return output.numpy()

    def warm_up(self) -> None:
        self._infer("det", np.zeros((1, self.DET_SIZE, self.DET_SIZE, 3), np.float32))
        self._infer("cls", np.zeros((1, self.CLS_HEIGHT, self.CLS_WIDTH, 3), np.float32))
        self._infer("rec", np.zeros((1, self.REC_HEIGHT, self.REC_MIN_WIDTH, 3), np.float32))
