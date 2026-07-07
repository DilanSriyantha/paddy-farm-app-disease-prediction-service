from pydantic import BaseModel, Field
from typing import Dict

class PredictionRequest(BaseModel):
    image_path: str = Field(
        ...,
        description="The absolute filesystem path where the NestJS backend stored the uploaded paddy leaf image.",
        example="public/uploads/image.jpg"
    )

class PredictionResponse(BaseModel):
    success: bool = Field(..., description="Indicates if the inference operaiton completed successfully.")
    disease: str = Field(..., description="The predicted dominant paddy leaf disease class.")
    confidence: float = Field(..., description="The confidence score of the winning prediction class (0.0 to 1.0).")
    raw_predictions: Dict[str, float] = Field(
        ...,
        description="A key-value dictionary containing the raw probability scores across all classes."
    )