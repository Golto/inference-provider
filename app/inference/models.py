
from typing import Literal, Optional
from pydantic import BaseModel


class Message(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str

    def to_dict(self):
        return {"role": self.role, "content": self.content}


class GenerationResult(BaseModel):
    """Résultat d'une génération"""
    content: str
    thinking_content: Optional[str] = None
    generation_time: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    finish_reason: Literal["stop", "length", "error"] = "stop"