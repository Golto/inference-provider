from typing import AsyncIterator
from fastapi import Depends, HTTPException, status
from fastapi.responses import StreamingResponse
import json
from .schemas import InferenceResponse, InferenceRequest, Message, UsageInfo
from ..router import get_router

from app.inference import get_inference_engine

router = get_router()


async def stream_response(generator) -> AsyncIterator[str]:
    """Convertit le générateur en format SSE (Server-Sent Events)"""
    try:
        for chunk in generator:
            # Format SSE
            yield f"data: {json.dumps({'content': chunk})}\n\n"
        yield "data: [DONE]\n\n"
    except Exception as e:
        yield f"data: {json.dumps({'error': str(e)})}\n\n"



@router.post("/inference", response_model=InferenceResponse, tags=["Inference"])
async def inference(request: InferenceRequest):
    """
    Effectue une inférence avec ou sans streaming
    """
    inference_engine = get_inference_engine(model_name=request.model_name)
    try:
        # Mode streaming
        if request.stream:
            generator = inference_engine.generate(
                messages=request.messages,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                enable_thinking=request.enable_thinking,
                stream=True
            )
            
            return StreamingResponse(
                stream_response(generator),
                media_type="text/event-stream"
            )
        
        # Mode normal (complet)
        result = inference_engine.generate(
            messages=request.messages,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            enable_thinking=request.enable_thinking,
            stream=False
        )
        
        return InferenceResponse(
            content=result.content,
            thinking_content=result.thinking_content,
            model=request.model_name,
            finish_reason=result.finish_reason,
            usage=UsageInfo(
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                total_tokens=result.total_tokens
            ),
            generation_time=result.generation_time
        )
        
    except Exception as e:
        # Erreur générique
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": f"Erreur lors de l'inférence: {str(e)}",
                "error_type": "internal_error"
            }
        )
