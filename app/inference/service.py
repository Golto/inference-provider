
from typing import Optional
from .generation import InferenceEngine


MODEL_NAME = "Qwen/Qwen3-0.6B"
CURRENT_ENGINE = InferenceEngine(
    model_name=MODEL_NAME,
    device="cpu"
)


def get_inference_engine(model_name: Optional[str] = None) -> InferenceEngine:
    """Retourne le moteur d'inférence courant"""
    # NOTE : Pas d'autres modèles pour le moment
    if model_name and model_name != MODEL_NAME:
        raise NotImplementedError(f"Le modèle `{model_name}` n'est pas servi.")
        
    return CURRENT_ENGINE