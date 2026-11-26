
import os

from dotenv import load_dotenv

from app.embeddings.ollama_embeddings import generate_embedding
from app.cache.qdrant_store import (
    client,
    COLLECTION_NAME,
    store_embedding
)
from app.llm.ollama_client import generate_llm_response


# ==========================================
# 1. LOAD ENVIRONMENT CONFIGURATION
# ==========================================

load_dotenv()

SIMILARITY_THRESHOLD = float(
    os.getenv("SIMILARITY_THRESHOLD", "0.95")
)


# ==========================================
# CACHE STATISTICS
# ==========================================

CACHE_STATS = {
    "total_requests": 0,
    "cache_hits": 0,
    "cache_misses": 0,
    "llm_calls": 0
}


# ==========================================
# 2. SEARCH SEMANTIC CACHE
# ==========================================

def search_cache(query: str, limit: int = 1):
    """
    Search Qdrant for semantically similar prompts.
    """

    query_vector = generate_embedding(query)

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=limit,
        with_payload=True
    ).points

    if not results:
        print("Cache MISS: No cached records found")
        return None

    best_match = results[0]

    if best_match.score < SIMILARITY_THRESHOLD:
        print("Cache MISS: Similarity below threshold")
        return None

    print("Cache HIT: Similar response found!")

    return {
        "prompt": best_match.payload["prompt"],
        "response": best_match.payload["response"],
        "similarity": best_match.score
    }


# ==========================================
# 3. CACHE HIT / MISS DECISION
# ==========================================

def get_cache_result(query: str):
    """
    Determine whether the query is a cache HIT or MISS.
    """

    cached_result = search_cache(query)

    if cached_result is not None:

        return {
            "cache_status": "HIT",
            "response": cached_result["response"],
            "similarity": cached_result["similarity"]
        }

    return {
        "cache_status": "MISS",
        "response": None,
        "similarity": None
    }


# ==========================================
# 4. GENERATE RESPONSE ON CACHE MISS
# ==========================================


def get_response(query: str):
    """
    Return cached response if HIT.
    Generate and store a new response if MISS.
    Update cache statistics.
    """

    CACHE_STATS["total_requests"] += 1

    result = get_cache_result(query)

    # CACHE HIT
    if result["cache_status"] == "HIT":

        CACHE_STATS["cache_hits"] += 1

        print("Returning cached response...")

        return result

    # CACHE MISS
    CACHE_STATS["cache_misses"] += 1
    CACHE_STATS["llm_calls"] += 1

    print("Generating response using Ollama...")

    generated_response = generate_llm_response(query)

    # STORE NEW RESPONSE IN QDRANT
    print("Storing generated response in Qdrant...")

    point_id = store_embedding(
        prompt=query,
        response=generated_response
    )

    print("New response stored successfully!")

    return {
        "cache_status": "MISS",
        "response": generated_response,
        "similarity": None,
        "point_id": point_id
    }



# ==========================================
# 5. CACHE STATISTICS
# ==========================================

def get_cache_statistics():
    """
    Calculate and return cache performance statistics.
    """

    total = CACHE_STATS["total_requests"]
    hits = CACHE_STATS["cache_hits"]
    misses = CACHE_STATS["cache_misses"]
    llm_calls = CACHE_STATS["llm_calls"]

    hit_rate = (hits / total * 100) if total > 0 else 0

    return {
        "total_requests": total,
        "cache_hits": hits,
        "cache_misses": misses,
        "llm_calls": llm_calls,
        "hit_rate": round(hit_rate, 2)
    }


# ==========================================
# 5. TEST SEMANTIC CACHE ENGINE
# ==========================================

if __name__ == "__main__":

    print("Semantic Cache Engine")
    print("=====================")

    print("Similarity Threshold:", SIMILARITY_THRESHOLD)

    queries = [
    "What is Artificial Intelligence?",
    "What is Artificial Intelligence?",
    "What is Artificial Intelligence?"]



    for query in queries:

        print("\n--------------------------------")

        print("User Query:", query)

        result = get_response(query)

        print("Cache Status:", result["cache_status"])

        print("Response:", result["response"])

        print("Similarity:", result["similarity"])

        print("--------------------------------")


    
    # ======================================
    # DISPLAY CACHE STATISTICS
    # ======================================

    stats = get_cache_statistics()

    print("\n========== CACHE STATISTICS ==========")

    print("Total Requests:", stats["total_requests"])
    print("Cache Hits:", stats["cache_hits"])
    print("Cache Misses:", stats["cache_misses"])
    print("LLM Calls:", stats["llm_calls"])
    print("Cache Hit Rate:", str(stats["hit_rate"]) + "%")

    print("======================================")

