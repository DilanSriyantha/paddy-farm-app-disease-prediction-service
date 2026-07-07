from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader
from app.core.config import settings

api_key_header = APIKeyHeader(name=settings.API_KEY_NAME, auto_error=True)

async def validate_api_key(api_key: str = Security(api_key_header)) -> str:
    """
    Validates that incoming microservice requests possess an API key matching the shared secret established in settings/environment variables.
    """

    if api_key != settings.PREDICTION_SERVICE_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing microservice API validation key."
        )
    return api_key