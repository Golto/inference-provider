from typing import Any, List, Dict, Optional, Union, Literal
from pydantic import BaseModel, Field

class Message(BaseModel):
    """Représente un message dans la conversation"""
    role: Literal["user", "assistant", "system"] = Field(
        ..., 
        description="Rôle de l'auteur du message"
    )
    content: str = Field(
        ..., 
        description="Contenu du message"
    )


class InferenceRequest(BaseModel):
    """Requête pour effectuer une inférence"""
    model_name: str = Field(
        default="Qwen/Qwen3-0.6B",
        description="Nom du modèle à utiliser (ex: 'Qwen3-0.6B')"
    )
    messages: List[Message] = Field(
        ..., 
        description="Liste des messages de la conversation",
        min_length=1
    )
    temperature: Optional[float] = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Contrôle la créativité des réponses (0.0 = déterministe, 2.0 = très créatif)"
    )
    max_tokens: Optional[int] = Field(
        default=1000,
        gt=0,
        description="Nombre maximum de tokens à générer"
    )
    top_p: Optional[float] = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Nucleus sampling - considère les tokens avec une probabilité cumulée de top_p"
    )
    stop: Optional[List[str]] = Field(
        default=None,
        description="Séquences où la génération doit s'arrêter"
    )
    stream: Optional[bool] = Field(
        default=False,
        description="Si True, retourne les tokens au fur et à mesure"
    )
    enable_thinking: Optional[bool] = Field(
        default=True,
        description="Bascule entre les modes thinking et non-thinking. True par défaut"
    )



class UsageInfo(BaseModel):
    """Informations sur l'utilisation des tokens"""
    prompt_tokens: int = Field(..., description="Nombre de tokens dans le prompt")
    completion_tokens: int = Field(..., description="Nombre de tokens générés")
    total_tokens: int = Field(..., description="Nombre total de tokens")


class InferenceResponse(BaseModel):
    """Réponse d'une inférence"""
    content: str = Field(..., description="Contenu de la réponse générée")
    thinking_content: Optional[str] = Field(
        default=None,
        description="Contenu du raisonnement précédent la réponse"
    )
    model: str = Field(..., description="Nom du modèle utilisé")
    finish_reason: Optional[Literal["stop", "length", "content_filter"]] = Field(
        default=None,
        description="Raison de l'arrêt de la génération"
    )
    usage: Optional[UsageInfo] = Field(
        default=None,
        description="Informations sur l'utilisation des tokens"
    )
    generation_time: float = Field(..., description="Temps de génération de la réponse")
    created_at: Optional[str] = Field(
        default=None,
        description="Timestamp de création de la réponse (ISO 8601)"
    )
    

class InferenceError(BaseModel):
    """Réponse d'erreur"""
    error: str = Field(..., description="Message d'erreur")
    error_type: Optional[str] = Field(
        default=None,
        description="Type d'erreur (ex: 'validation_error', 'rate_limit', 'model_error')"
    )
    details: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Détails supplémentaires sur l'erreur"
    )