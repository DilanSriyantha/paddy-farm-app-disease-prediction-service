import os
import numpy as np
import tensorflow as tf
import keras
from fastapi import HTTPException, status
from app.core.config import settings

class PaddyLeafDiseasePredictor:
    def __init__(self):
        self.model = None
        self.class_names = ["Bacterial leaf blight", "Brown spot", "Leaf smut"]

    def load_model(self) -> None:
        """Loads native custom Keras 3 model on startup."""
        if not os.path.exists(settings.MODEL_PATH):
            raise RuntimeError(f"Model file missing at {settings.MODEL_PATH}")
        try:
            self.model = keras.models.load_model(settings.MODEL_PATH)
        except Exception as e:
            raise RuntimeError(f"Error loading compiled Keras model: {str(e)}")
        
    def _preprocess(self, image_path: str) -> np.ndarray:
        if not os.path.exists(image_path):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Uploaded file path does not exist on server storage."
            )
        try:
            size = (settings.TARGET_IMAGE_SIZE, settings.TARGET_IMAGE_SIZE)

            img = keras.utils.load_img(image_path, color_mode="rgb", target_size=size)
            img_array = keras.utils.img_to_array(img)

            return np.expand_dims(img_array, axis=0)
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Inference input transformation error: {str(e)}"
            )
        
    def predict(self, image_path: str) -> dict:
        if self.model is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Inference pipeline uninitialized."
            )
        
        tensor = self._preprocess(image_path)
        predictions = self.model.predict(tensor)

        max_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][max_idx])

        return {
            "success": True,
            "disease": self.class_names[max_idx],
            "confidence": round(confidence, 4),
            "raw_predictions": {self.class_names[i]: float(predictions[0][i]) for i in range(len(self.class_names))}
        }
    
predictor = PaddyLeafDiseasePredictor()