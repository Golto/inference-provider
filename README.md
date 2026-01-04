
# Inference Provider

> Serveur d'inférence LLM local et personnel pour un accès illimité et sans contraintes

## 📋 Description

Inference Provider est un serveur d'inférence local conçu pour avoir un accès simple et illimité à un modèle de langage (LLM). Idéal pour le développement, les requêtes nombreuses pour une utilisation agentique, ou simplement pour avoir le contrôle total sur les inférences sans dépendre de services cloud tiers.

**Caractéristiques principales :**
- API REST compatible avec FastAPI
- Support du streaming en temps réel (Server-Sent Events)
- Mode "thinking" pour le raisonnement explicite
- Sans limitation de requêtes ou de tokens
- Confidentialité totale (tout reste local)

## 🎯 Cas d'usage

- Développement d'applications IA sans frais d'API
- Prototypage et expérimentation avec des LLMs
- Tests de prompts et d'architectures conversationnelles
- Confidentialité des données

## 🛠️ Installation

### Prérequis

- Python 3.11+
- [uv](https://github.com/astral-sh/uv) (gestionnaire de paquets rapide)

### Cloner le repository

```bash
git clone https://github.com/Golto/inference-provider.git
cd inference-provider
```

### Installer les dépendances

```bash
uv sync
```

Cela installera automatiquement toutes les dépendances nécessaires, notamment :
- FastAPI
- Transformers
- PyTorch
- Pydantic

## 🚀 Démarrage rapide

### Lancer le serveur

```bash
uv run main.py
```

Le serveur démarre sur `http://localhost:8000`

### Documentation interactive

Une fois le serveur lancé, accédez à :
- **Swagger UI** : http://localhost:8000/docs
- **ReDoc** : http://localhost:8000/redoc

### Exemple d'utilisation

```python
import requests

response = requests.post(
    "http://localhost:8000/inference",
    json={
        "model_name": "Qwen/Qwen3-0.6B",
        "messages": [
            {"role": "user", "content": "Explique-moi la relativité"}
        ],
        "temperature": 0.7,
        "max_tokens": 500
    }
)

print(response.json()["content"])
```

### Streaming

```python
import requests
import json

response = requests.post(
    "http://localhost:8000/inference",
    json={
        "model_name": "Qwen/Qwen3-0.6B",
        "messages": [
            {"role": "user", "content": "Écris une histoire courte"}
        ],
        "stream": True
    },
    stream=True
)

for line in response.iter_lines():
    if line:
        data = line.decode('utf-8')
        if data.startswith('data: '):
            content = json.loads(data[6:])
            if content != '[DONE]':
                print(content.get('content', ''), end='', flush=True)
```

## 📊 Endpoints disponibles

### `POST /inference`

Effectue une inférence avec le modèle spécifié.

**Paramètres :**
- `model_name` (str) : Nom du modèle HuggingFace
- `messages` (List[Message]) : Liste des messages de conversation
- `temperature` (float, optionnel) : Contrôle de la créativité (0.0-2.0, défaut: 0.7)
- `max_tokens` (int, optionnel) : Nombre max de tokens à générer (défaut: 1000)
- `top_p` (float, optionnel) : Nucleus sampling (0.0-1.0, défaut: 1.0)
- `stream` (bool, optionnel) : Active le streaming (défaut: false)

**Réponse :**
```json
{
  "content": "La réponse générée...",
  "model": "Qwen/Qwen3-0.6B",
  "finish_reason": "stop",
  "usage": {
    "prompt_tokens": 25,
    "completion_tokens": 150,
    "total_tokens": 175
  }
}
```

### `GET /health`

Vérifie la santé du service.

## ⚙️ Configuration

### Modèles supportés

Le serveur ne peut charger qu'un modèle pour le moment : **Qwen/Qwen3-0.6B** (Restriction CPU)

## 🔧 Limitations techniques

### Compatibilité GPU

La carte graphique **NVIDIA GeForce GTX 1050 Ti** (architecture `sm_61`) n'est malheureusement **pas compatible** avec les versions récentes de PyTorch et CUDA nécessaires pour l'inférence LLM moderne.

**Problèmes rencontrés :**
- PyTorch 2.0+ requiert CUDA compute capability `sm_70` minimum
- La GTX 1050 Ti ne supporte que jusqu'à `sm_61`
- Quantization (torchao, bitsandbytes) incompatible

**Solution adoptée :**
- Utilisation du CPU avec optimisations
- Modèles de petite taille (~600M paramètres)
- Performance acceptable pour le développement local (4-7 tokens/sec)

## 📄 Licence

Ce projet est sous licence MIT. Voir le fichier [LICENSE](LICENSE) pour plus de détails.