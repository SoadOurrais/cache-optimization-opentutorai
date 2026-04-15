import redis
import hashlib
import json
import time
import numpy as np
import os
import requests
from sentence_transformers import SentenceTransformer
from typing import Optional

# =========================
# 🔧 CONFIG
# =========================
REDIS_HOST = "172.20.0.4"
REDIS_PORT = 6379
CACHE_TTL = 3600
SIMILARITY_THRESHOLD = 0.75

# =========================
# 🔌 REDIS CONNECTION
# =========================
def get_redis():
    return redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)

# =========================
# 🧠 EMBEDDING MODEL
# =========================
model = SentenceTransformer("all-MiniLM-L6-v2")

# =========================
# 🔑 UTILS
# =========================
def hash_prompt(prompt: str) -> str:
    return hashlib.sha256(prompt.encode()).hexdigest()

def cosine_similarity(vec1, vec2):
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

# =========================
# ⚡ CACHE EXACT
# =========================
def get_exact_cache(prompt: str) -> Optional[str]:
    key = f"exact:{hash_prompt(prompt)}"
    return get_redis().get(key)

def set_exact_cache(prompt: str, response: str):
    key = f"exact:{hash_prompt(prompt)}"
    get_redis().setex(key, CACHE_TTL, response)

# =========================
#  CACHE SEMANTIQUE
# =========================
def get_semantic_cache(prompt: str) -> Optional[str]:
    query_embedding = model.encode(prompt)
    keys = get_redis().keys("semantic:*")
    for key in keys:
        data = json.loads(get_redis().get(key))
        stored_embedding = np.array(data["embedding"])
        sim = cosine_similarity(query_embedding, stored_embedding)
        if sim >= SIMILARITY_THRESHOLD:
            return data["response"]
    return None

def set_semantic_cache(prompt: str, response: str):
    embedding = model.encode(prompt).tolist()
    key = f"semantic:{time.time()}"
    value = {
        "prompt": prompt,
        "response": response,
        "embedding": embedding
    }
    get_redis().setex(key, CACHE_TTL, json.dumps(value))

# =========================
# LLM CALL (OLLAMA)
# =========================
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "mistral"

def call_llm(prompt: str) -> str:
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False
    }
    response = requests.post(OLLAMA_URL, json=payload)
    result = response.json()
    return result.get("response", "")

# =========================
#  MAIN FUNCTION
# =========================
def get_response_with_cache(prompt: str) -> dict:
    start_time = time.time()

    # 1️⃣ Exact cache
    exact = get_exact_cache(prompt)
    if exact:
        return {
            "response": exact,
            "source": "exact_cache",
            "latency": time.time() - start_time
        }

    # 2️⃣ Semantic cache
    semantic = get_semantic_cache(prompt)
    if semantic:
        set_exact_cache(prompt, semantic)
        return {
            "response": semantic,
            "source": "semantic_cache",
            "latency": time.time() - start_time
        }

    # 3️⃣ LLM
    llm_response = call_llm(prompt)
    set_exact_cache(prompt, llm_response)
    set_semantic_cache(prompt, llm_response)
    return {
        "response": llm_response,
        "source": "llm",
        "latency": time.time() - start_time
    }
