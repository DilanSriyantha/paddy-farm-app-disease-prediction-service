from pydantic_settings import BaseSettings
from pydantic import Field

class Settings(BaseSettings):
    API_V1_STR: str = "/api/v1"
    PROJECT_NAME: str = "Rice Leaf Disease Custom CNN Service"

    PREDICTION_SERVICE_API_KEY: str = Field(
        default="SECRET_SHARED_TOKEN",
        env="PREDICTION_SERVICE_API_KEY"
    )
    API_KEY_NAME: str = "X-Prediction-API-Key"

    MODEL_PATH: str = Field(
        default="models/rice_leaf_cnn.keras",
        env="MODEL_PATH"
    )
    TARGET_IMAGE_SIZE: int = Field(
        default=128,
        env="TARGET_IMAGE_SIZE"
    )

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True

settings = Settings()