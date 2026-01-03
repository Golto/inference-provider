from .router import get_router

# Load routes
from . import (
    public,
    inference,
)

__all__ = [
    "get_router"
]