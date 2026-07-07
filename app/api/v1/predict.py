from fastapi import APIRouter, Depends, status
from app.api.deps import validate_api_key
from app.schemas.predict import PredictionRequest, PredictionResponse
from app.services.predictor import predictor

router = APIRouter()

@router.get("/")
async def index():
    return "Hello, world!"

@router.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Predict paddy leaf disease from local file path",
    description="Triggers a custom Keras CNN model against an absolute server file path supplied by NestJS.",
    dependencies=[Depends(validate_api_key)]
)
async def predict_paddy_disease(payload: PredictionRequest):
    result = predictor.predict(payload.image_path)
    return result