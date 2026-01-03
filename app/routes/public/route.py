from app.__about__ import NAME, VERSION, DESCRIPTION, SERVICE_NAME
from .schemas import RootResponse, HealthCheckResponse
from ..router import get_router

router = get_router()


@router.get("/", response_model=RootResponse, tags=["Health"])
async def root():
    """Point d'entrée de l'API"""
    return RootResponse(
        name=NAME,
        version=VERSION,
        description=DESCRIPTION
    )


@router.get("/health", response_model=HealthCheckResponse, tags=["Health"])
async def health_check():
    """Vérification de l'état de l'API"""
    return HealthCheckResponse(
        status="healthy",
        service=SERVICE_NAME
    )