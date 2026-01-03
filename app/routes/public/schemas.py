
from pydantic import BaseModel, Field


class RootResponse(BaseModel):
    """Réponse de présentation pour le point d'entrée de l'API"""
    name: str
    version: str
    description: str


class HealthCheckResponse(BaseModel):
    """Réponse de vérification de l'état de l'API"""
    status: str
    service: str