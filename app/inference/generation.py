
import torch
import time
from typing import List, Optional, Dict, Tuple, Iterator
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from threading import Thread
from .models import Message, GenerationResult


class InferenceEngine:
    """Moteur d'inférence avec support du streaming"""

    def __init__(self, model_name: str, device: Optional[str] = None):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        # Chargement du tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Chargement du modèle
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            # NOTE "GPU0 NVIDIA GeForce GTX 1050 Ti" too old for CUDA support
            #      sm_61 is not supported anymore, can't use: devide_map="auto"
            device_map=None,
        )
        self.model.to(self.device)
        self.model.eval()


    def _prepare_messages(self, messages: List[Message]) -> List[Dict[str, str]]:
        """Convertit les messages Pydantic en format dict pour le tokenizer"""
        return [msg.model_dump() for msg in messages]


    def _tokenize(
        self, 
        messages: List[Message],
        enable_thinking: bool = True
    ) -> Dict[str, torch.Tensor]:
        """Tokenise les messages"""
        messages_dict = self._prepare_messages(messages)
        
        text = self.tokenizer.apply_chat_template(
            messages_dict,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking
        )
        
        return self.tokenizer([text], return_tensors="pt").to(self.device)


    def _parse_thinking(self, output_ids: List[int]) -> Tuple[str, str]:
        """Sépare le contenu de réflexion du contenu principal"""
        try:
            # Cherche le token </think> (151668)
            think_end_token = 151668
            index = len(output_ids) - output_ids[::-1].index(think_end_token)
        except ValueError:
            index = 0

        thinking_content = self.tokenizer.decode(
            output_ids[:index], 
            skip_special_tokens=True
        ).strip()
        
        content = self.tokenizer.decode(
            output_ids[index:], 
            skip_special_tokens=True
        ).strip()
        
        return thinking_content, content


    def generate(
        self,
        messages: List[Message],
        max_tokens: int = 32768,
        temperature: float = 0.7,
        top_p: float = 1.0,
        enable_thinking: bool = True,
        stream: bool = False
    ) -> GenerationResult | Iterator[str]:
        """
        Génère une réponse (avec ou sans streaming)
        
        Args:
            messages: Liste des messages de la conversation
            max_tokens: Nombre maximum de tokens à générer
            temperature: Contrôle la créativité
            top_p: Nucleus sampling
            enable_thinking: Active le mode réflexion
            stream: Active le mode streaming
            
        Returns:
            - GenerationResult si stream=False
            - Iterator[str] si stream=True
        """
        if stream:
            return self._generate_stream(
                messages, max_tokens, temperature, top_p, enable_thinking
            )
        else:
            return self._generate_complete(
                messages, max_tokens, temperature, top_p, enable_thinking
            )

    def _generate_complete(
        self,
        messages: List[Message],
        max_tokens: int,
        temperature: float,
        top_p: float,
        enable_thinking: bool
    ) -> GenerationResult:
        """Génération complète (non-streaming)"""
        
        model_inputs = self._tokenize(messages, enable_thinking)
        prompt_tokens = model_inputs.input_ids.shape[1]
        
        start_time = time.time()
        
        with torch.no_grad():
            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=temperature > 0,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        
        # Synchronisation GPU si nécessaire
        if self.device == "cuda":
            torch.cuda.synchronize()
        
        generation_time = time.time() - start_time
        
        # Extraction des tokens générés
        output_ids = generated_ids[0][prompt_tokens:].tolist()
        completion_tokens = len(output_ids)
        
        # Parsing du contenu
        thinking_content, content = self._parse_thinking(output_ids)
        
        return GenerationResult(
            content=content,
            thinking_content=thinking_content if enable_thinking else None,
            generation_time=generation_time,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            finish_reason="stop" if len(output_ids) < max_tokens else "length"
        )


    def _generate_stream(
        self,
        messages: List[Message],
        max_tokens: int,
        temperature: float,
        top_p: float,
        enable_thinking: bool
    ) -> Iterator[str]:
        """Génération en streaming"""
        
        model_inputs = self._tokenize(messages, enable_thinking)
        
        # Créer un streamer
        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True
        )
        
        # Paramètres de génération
        generation_kwargs = {
            **model_inputs,
            "max_new_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "do_sample": temperature > 0,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "streamer": streamer,
        }
        
        # Lancer la génération dans un thread séparé
        thread = Thread(target=self.model.generate, kwargs=generation_kwargs)
        thread.start()
        
        # Streamer les tokens au fur et à mesure
        for text in streamer:
            yield text


    def cleanup(self):
        """Libère les ressources"""
        if hasattr(self, 'model'):
            del self.model
        if self.device == "cuda":
            torch.cuda.empty_cache()

