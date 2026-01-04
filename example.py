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