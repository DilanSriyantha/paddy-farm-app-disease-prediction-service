from fastapi import APIRouter
from app.api.v1 import predict

api_v1_router = APIRouter()

api_v1_router.include_router(predict.router, tags=["Paddy Leaf Disease Inference"])