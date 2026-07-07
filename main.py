from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.core.config import settings
from app.api.v1 import api_v1_router
from app.services.predictor import predictor

@asynccontextmanager
async def lifespan(app: FastAPI):
    predictor.load_model()
    yield

app = FastAPI(
    title=settings.PROJECT_NAME,
    lifespan=lifespan,
    openapi_url=f"{settings.API_V1_STR}/openapi.json",
    docs_url="/docs"
)

app.include_router(api_v1_router, prefix=settings.API_V1_STR)