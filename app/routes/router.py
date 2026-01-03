from fastapi import APIRouter

_router = APIRouter()

def get_router():
    """Retourne le routeur principal de l'application"""
    return _router