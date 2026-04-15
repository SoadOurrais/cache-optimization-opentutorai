# 🚀 Cache Optimization — Redis (Exact + Sémantique)

## 📌 Contexte de la tâche

**Tâche PFE :** Mettre en place une architecture d'optimisation basée sur le caching (exact + sémantique) avec Redis  
**Projet :** Open TutorAI Community Edition  
**Objectif :** Réduire les temps de réponse du LLM local (Ollama/Mistral) en évitant les appels répétitifs pour des questions identiques ou similaires.

---

## 🧠 Problème identifié

Dans Open TutorAI, chaque question envoyée à Ollama (LLM local) prend entre **20 et 30 secondes** pour générer une réponse. Si plusieurs utilisateurs posent la même question (ou des questions similaires), le système recharge entièrement le modèle à chaque fois — ce qui est coûteux en temps et en ressources CPU/RAM.

---

## 🏗️ Architecture mise en place

```
Utilisateur
     ↓
OpenTutor Backend
     ↓
POST /api/cache/generate
     ↓
┌─────────────────────────────┐
│        Redis Cache          │
│                             │
│  1️⃣ Cache Exact (SHA256)    │ ──→ HIT → réponse en 0.001s ⚡
│  2️⃣ Cache Sémantique        │ ──→ HIT → réponse en 0.067s ⚡
│     (Embeddings + Cosinus)  │
│  3️⃣ MISS                    │ ──→ Ollama → ~26s → stockage Redis
└─────────────────────────────┘
```

---

## 📁 Fichiers créés / modifiés

| Fichier | Type | Rôle |
|--------|------|------|
| `backend/cache_middleware.py` | Nouveau | Logique complète du cache (exact + sémantique + appel Ollama) |
| `backend/open_tutorai/routers/cache_router.py` | Nouveau | Endpoint FastAPI `/api/cache/generate` |
| `backend/open_tutorai/main.py` | Modifié | Enregistrement du cache_router dans l'application |
| `docker-compose.yml` | Modifié | Ajout du container Redis + variables d'environnement |
| `backend/test_cache.py` | Nouveau | Script de test des 3 niveaux de cache |

---

## ⚙️ Détail technique des composants

### 1. Cache Exact (SHA256)

Chaque prompt est haché avec SHA256. Si la même question est posée une deuxième fois, la réponse est retournée directement depuis Redis sans appeler Ollama.

```python
def get_cache_key(prompt: str):
    return hashlib.sha256(prompt.encode()).hexdigest()

def get_exact_cache(prompt: str):
    key = f"exact:{get_cache_key(prompt)}"
    cached = r.get(key)
    if cached:
        return json.loads(cached)
    return None
```

**Avantage :** Ultra-rapide (0.001s), zéro appel au LLM.

---

### 2. Cache Sémantique (Embeddings + Similarité Cosinus)

Utilise le modèle `all-MiniLM-L6-v2` de SentenceTransformers pour convertir chaque prompt en vecteur d'embedding. Si une nouvelle question est **sémantiquement proche** d'une question déjà en cache (similarité cosinus ≥ 0.75), la réponse mise en cache est retournée.

```python
model = SentenceTransformer("all-MiniLM-L6-v2")

def cosine_similarity(vec1, vec2):
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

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
```

**Avantage :** Retourne une réponse pertinente pour des questions formulées différemment mais avec le même sens.

**Exemple :**
- Question 1 : *"quest ce que python"* → appel Ollama → stocké
- Question 2 : *"quest ce que le langage python"* → **semantic_cache** ✅ (similarité = 0.82)

---

### 3. Endpoint FastAPI

Un nouvel endpoint a été ajouté dans le backend d'Open TutorAI :

```
POST /api/cache/generate
Content-Type: application/json

{
  "model": "mistral",
  "prompt": "quest ce que python"
}
```

**Réponse :**
```json
{
  "source": "exact_cache",
  "latency": 0.001,
  "response": { ... }
}
```

Le champ `source` indique clairement d'où vient la réponse :
- `ollama` → appel direct au LLM
- `exact_cache` → cache exact Redis
- `semantic_cache` → cache sémantique Redis

---

### 4. Infrastructure Docker

Redis a été ajouté comme service dans `docker-compose.yml` :

```yaml
redis:
  image: redis:7-alpine
  container_name: redis-cache
  ports:
    - "6379:6379"
  networks:
    - app-network
  restart: always
```

---

## 📊 Résultats de performance mesurés

| Niveau de cache | Question | Source | Latence |
|----------------|----------|--------|---------|
| Aucun (1er appel) | "quest ce que python" | `ollama` | **26.099s** |
| Cache exact | "quest ce que python" | `exact_cache` | **0.001s** ⚡ |
| Cache sémantique | "quest ce que le langage python" | `semantic_cache` | **0.067s** ⚡ |
| Cache exact (test_cache.py) | "Big Data" | `exact_cache` | **0.002s** ⚡ |
| Cache sémantique (test_cache.py) | prompt similaire | `semantic_cache` | **0.021s** ⚡ |

### Gain de performance

| Comparaison | Facteur d'amélioration |
|-------------|----------------------|
| Ollama vs Cache Exact | **x26 000** fois plus rapide |
| Ollama vs Cache Sémantique | **x387** fois plus rapide |

---

## 🧪 Comment tester

### Test manuel via curl

```bash
# 1er appel → Ollama
curl -X POST http://localhost:8080/api/cache/generate \
  -H "Content-Type: application/json" \
  -d '{"model":"mistral","prompt":"quest ce que python"}'

# 2ème appel → Cache exact
curl -X POST http://localhost:8080/api/cache/generate \
  -H "Content-Type: application/json" \
  -d '{"model":"mistral","prompt":"quest ce que python"}'

# Question similaire → Cache sémantique
curl -X POST http://localhost:8080/api/cache/generate \
  -H "Content-Type: application/json" \
  -d '{"model":"mistral","prompt":"quest ce que le langage python"}'
```

### Script de test automatisé

```bash
cd backend
python3 test_cache.py
```

### Voir les clés Redis

```bash
docker exec redis-cache redis-cli KEYS "*"
```

---

## 🔧 Variables de configuration

| Variable | Valeur | Description |
|----------|--------|-------------|
| `REDIS_HOST` | `172.20.0.4` | IP du container Redis |
| `REDIS_PORT` | `6379` | Port Redis |
| `CACHE_TTL` | `3600` | Durée de vie du cache (1 heure) |
| `SIMILARITY_THRESHOLD` | `0.75` | Seuil de similarité cosinus |
| `OLLAMA_URL` | `http://172.20.0.1:11434` | URL du LLM local |
| `MODEL_NAME` | `mistral` | Modèle Ollama utilisé |

---

## 📚 Technologies utilisées

| Technologie | Version | Rôle |
|------------|---------|------|
| Redis | 7-alpine | Stockage clé-valeur du cache |
| SentenceTransformers | latest | Génération des embeddings sémantiques |
| all-MiniLM-L6-v2 | - | Modèle d'embedding léger et rapide |
| FastAPI | latest | Endpoint REST du cache |
| NumPy | latest | Calcul de similarité cosinus |
| Ollama + Mistral 7B | Q4_K_M | LLM local utilisé en fallback |
| Docker | - | Conteneurisation de Redis |

---

## ✅ Conclusion

Cette architecture de caching hybride (exact + sémantique) permet de :

1. **Réduire drastiquement la charge sur Ollama** — seules les nouvelles questions inconnues atteignent le LLM
2. **Améliorer l'expérience utilisateur** — réponses quasi-instantanées pour les questions répétées
3. **Optimiser les ressources serveur** — moins d'appels = moins de RAM/CPU utilisés par le modèle
4. **Être transparent** — le champ `source` dans la réponse permet de mesurer l'efficacité du cache en temps réel

Cette solution est intégrée directement dans le backend d'Open TutorAI sans modifier l'architecture existante (Gemini, Open WebUI, pipeline avatar).
