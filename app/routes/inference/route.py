from typing import AsyncIterator
from fastapi import Depends, HTTPException, status
from fastapi.responses import StreamingResponse
import json
from .schemas import InferenceResponse, InferenceRequest, Message, UsageInfo
from ..router import get_router



# from app.inference import _inference

router = get_router()


@router.post("/inference", response_model=InferenceResponse, tags=["Inference"])
async def inference(
    request: InferenceRequest
):
    """
    Effectue une inférence avec le modèle spécifié.
    
    Args:
        request: Requête d'inférence contenant le modèle et les messages
        
    Returns:
        InferenceResponse: Réponse générée par le modèle
        
    Raises:
        HTTPException: En cas d'erreur lors de l'inférence
    """
    try:
        return InferenceResponse(
            content="No response yet.",
            model="none"
        )
        # Appel à la fonction d'inférence
        response = await _inference( # FIXME response
            model_name=request.model_name,
            messages=request.messages,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            top_p=request.top_p,
            stop=request.stop,
            stream=request.stream,
            enable_thinking=request.enable_thinking
        )

        # TODO ne pas mettre de modèles pydantic côté app/inference
        # et faire _inference (renommer ?)
        
        return response
        
    except ValueError as e:
        # Erreur de validation (ex: modèle inconnu)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": str(e),
                "error_type": "validation_error"
            }
        )
    except PermissionError as e:
        # Erreur d'authentification/autorisation
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "error": str(e),
                "error_type": "authentication_error"
            }
        )
    except TimeoutError as e:
        # Timeout lors de l'appel au modèle
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail={
                "error": "Le modèle a mis trop de temps à répondre",
                "error_type": "timeout_error"
            }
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
    



# # routes/inference.py

# from .models import InferenceResponse, InferenceRequest, Message, UsageInfo
# from ..router import get_router
# from app.inference.inference_service import InferenceService

# router = get_router()


# async def stream_response(generator) -> AsyncIterator[str]:
#     """Convertit le générateur en format SSE (Server-Sent Events)"""
#     try:
#         for chunk in generator:
#             # Format SSE
#             yield f"data: {json.dumps({'content': chunk})}\n\n"
#         yield "data: [DONE]\n\n"
#     except Exception as e:
#         yield f"data: {json.dumps({'error': str(e)})}\n\n"


# @router.post("/inference", response_model=InferenceResponse, tags=["Inference"])
# async def inference(request: InferenceRequest):
#     """
#     Effectue une inférence avec ou sans streaming
#     """
#     try:
#         # Mode streaming
#         if request.stream:
#             generator = await InferenceService.generate(
#                 model_name=request.model_name,
#                 messages=request.messages,
#                 max_tokens=request.max_tokens,
#                 temperature=request.temperature,
#                 top_p=request.top_p,
#                 stream=True
#             )
            
#             return StreamingResponse(
#                 stream_response(generator),
#                 media_type="text/event-stream"
#             )
        
#         # Mode normal (complet)
#         result = await InferenceService.generate(
#             model_name=request.model_name,
#             messages=request.messages,
#             max_tokens=request.max_tokens,
#             temperature=request.temperature,
#             top_p=request.top_p,
#             stream=False
#         )
        
#         return InferenceResponse(
#             content=result.content,
#             model=request.model_name,
#             finish_reason=result.finish_reason,
#             usage=UsageInfo(
#                 prompt_tokens=result.prompt_tokens,
#                 completion_tokens=result.completion_tokens,
#                 total_tokens=result.total_tokens
#             )
#         )
        
#     except Exception as e:
#         raise HTTPException(
#             status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
#             detail=f"Erreur lors de l'inférence: {str(e)}"
#         )