import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from app.inference.utils import get_device_info
from app.inference.service import get_inference_engine
from app.inference.models import Message


MESSAGES = [
    Message(
        role="user",
        content="Hi!"
    )
]

def main():
    print("Starting...")
    # ---- Device info (non chronométré) ----
    get_device_info()

    print("Loading Inference Engine...")
    engine = get_inference_engine()

    messages_dict = engine._prepare_messages(MESSAGES)
    print(messages_dict)

    tokens = engine._tokenize(MESSAGES, enable_thinking=True)
    print(tokens)
    
    print("Loaded Inference Engine")

    result = engine.generate(MESSAGES, max_tokens=256, temperature=0.7, top_p=1.0, enable_thinking=True, stream=False)
    
    print(f"Token throughput: {result.total_tokens / result.generation_time:.3f} tokens/s")
    print("Thinking content:\n", result.thinking_content)
    print("Content:\n", result.content)


def streaming():
    import time
    print("Loading Inference Engine...")
    engine = get_inference_engine()
    
    print("Loaded Inference Engine")
    print("\n" + "="*50)
    print("Streaming generation (affichage en temps réel):")
    print("="*50 + "\n")

    iterator = engine.generate(
        MESSAGES, 
        max_tokens=256, 
        temperature=0.7, 
        top_p=1.0, 
        enable_thinking=True, 
        stream=True
    )
    
    # Affichage en temps réel token par token
    full_response = ""
    start_time = time.time()
    token_count = 0
    
    try:
        for chunk in iterator:
            # Afficher le chunk sans retour à la ligne
            print(chunk, end="", flush=True)
            full_response += chunk
            token_count += 1
        
        # Ligne vide après la génération
        print("\n")
        
    except Exception as e:
        print(f"\n\nErreur pendant le streaming: {e}")
    
    elapsed = time.time() - start_time
    
    # Statistiques finales
    print("\n" + "="*50)
    print("Statistiques du streaming:")
    print("="*50)
    print(f"Temps total: {elapsed:.2f}s")
    print(f"Nombre de tokens: {token_count}")
    print(f"Débit: {token_count / elapsed:.2f} tokens/s")
    print(f"Longueur totale: {len(full_response)} caractères")
    print("\n" + "="*50)
    print("Réponse complète:")
    print("="*50)
    print(full_response)



def streaming_with_callback():
    """Version avec callback pour traiter chaque chunk"""
    import time
    print("Loading Inference Engine...")
    engine = get_inference_engine()
    
    print("Loaded Inference Engine\n")

    chunks = []
    
    def on_token(chunk: str):
        """Callback appelé pour chaque token généré"""
        print(chunk, end="", flush=True)
        chunks.append(chunk)
    
    iterator = engine.generate(
        MESSAGES, 
        max_tokens=256, 
        temperature=0.7, 
        top_p=1.0, 
        enable_thinking=True, 
        stream=True
    )
    
    start_time = time.time()
    
    for chunk in iterator:
        on_token(chunk)
    
    elapsed = time.time() - start_time
    full_response = "".join(chunks)
    
    print(f"\n\nGénération terminée en {elapsed:.2f}s")
    print(f"Tokens générés: {len(chunks)}")
    print(f"Débit: {len(chunks) / elapsed:.2f} tokens/s")
    print("\n" + "="*50)
    print("Réponse complète:")
    print("="*50)
    print(full_response)



if __name__ == "__main__":
    # main()
    # streaming()
    streaming_with_callback()