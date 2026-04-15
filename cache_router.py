from fastapi import APIRouter
from pydantic import BaseModel
import requests
import redis
import hashlib
import json
import time
import numpy as np
import os
import sys

sys.path.insert(0, '/app/backend')
from sentence_transformers import SentenceTransformer

router = APIRouter(prefix="/api/cache", tags=["Cache"])

# =========================
# CONFIG
# =========================
REDIS_HOST = "172.20.0.4"
REDIS_PORT = 6379
CACHE_TTL = 3600
SIMILARITY_THRESHOLD = 0.75
OLLAMA_URL = "http://172.20.0.1:11434/api/generate"

r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)
model = SentenceTransformer("all-MiniLM-L6-v2")

# =========================
# REQUEST SCHEMA
# =========================
class PromptRequest(BaseModel):
    prompt: str
    model: str = "mistral"

# =========================
# UTILS
# =========================
def get_cache_key(prompt: str):
    return hashlib.sha256(prompt.encode()).hexdigest()

def cosine_similarity(vec1, vec2):
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

# =========================
# CACHE EXACT
# =========================
def get_exact_cache(prompt: str):
    key = f"exact:{get_cache_key(prompt)}"
    cached = r.get(key)
    if cached:
        return json.loads(cached)
    return None

def set_exact_cache(prompt: str, response: dict):
    key = f"exact:{get_cache_key(prompt)}"
    r.setex(key, CACHE_TTL, json.dumps(response))

# =========================
# CACHE SEMANTIQUE
# =========================
def get_semantic_cache(prompt: str):
    query_embedding = model.encode(prompt)
    keys = r.keys("semantic:*")
    for key in keys:
        data = json.loads(r.get(key))
        stored_embedding = np.array(data["embedding"])
        sim = cosine_similarity(query_embedding, stored_embedding)
        if sim >= SIMILARITY_THRESHOLD:
            return data["response"]
    return None

def set_semantic_cache(prompt: str, response: dict):
    embedding = model.encode(prompt).tolist()
    key = f"semantic:{time.time()}"
    r.setex(key, CACHE_TTL, json.dumps({
        "prompt": prompt,
        "response": response,
        "embedding": embedding
    }))

# =========================
# OLLAMA CALL
# =========================
def call_ollama(prompt: str, model_name: str) -> dict:
    payload = {"model": model_name, "prompt": prompt, "stream": False}
    response = requests.post(OLLAMA_URL, json=payload)
    return response.json()

# =========================
# MAIN ENDPOINT
# =========================
@router.post("/generate")
def generate_with_cache(request: PromptRequest):
    start = time.time()

    # 1️⃣ Cache exact
    exact = get_exact_cache(request.prompt)
    if exact:
        return {
            "source": "exact_cache",
            "latency": round(time.time() - start, 3),
            "response": exact
        }

    # 2️⃣ Cache sémantique
    semantic = get_semantic_cache(request.prompt)
    if semantic:
        set_exact_cache(request.prompt, semantic)
        return {
            "source": "semantic_cache",
            "latency": round(time.time() - start, 3),
            "response": semantic
        }

    # 3️⃣ Ollama
    result = call_ollama(request.prompt, request.model)
    set_exact_cache(request.prompt, result)
    set_semantic_cache(request.prompt, result)

    return {
        "source": "ollama",
        "latency": round(time.time() - start, 3),
        "response": result
    }
