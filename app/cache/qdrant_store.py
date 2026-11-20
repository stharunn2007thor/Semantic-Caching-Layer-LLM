
import os
import uuid

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct
)

from app.embeddings.ollama_embeddings import generate_embedding
from qdrant_client.models import Filter


# Load environment variables
load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
COLLECTION_NAME = os.getenv(
    "QDRANT_COLLECTION",
    "semantic_cache"
)


# Connect to Qdrant
client = QdrantClient(url=QDRANT_URL)


def check_connection():
    """Check Qdrant database connection."""

    collections = client.get_collections()

    print("Successfully connected to Qdrant!")

    for collection in collections.collections:
        print("Collection:", collection.name)


def create_collection():
    """Create the semantic cache collection."""

    if client.collection_exists(COLLECTION_NAME):
        print("Collection already exists!")
        return

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=768,
            distance=Distance.COSINE
        )
    )

    print("Collection created successfully!")


def store_embedding(prompt: str, response: str):
    """
    Generate an embedding and store it in Qdrant.
    """

    # Generate vector from prompt
    vector = generate_embedding(prompt)

    # Create unique point ID
    point_id = str(uuid.uuid4())

    # Prepare data for Qdrant
    point = PointStruct(
        id=point_id,
        vector=vector,
        payload={
            "prompt": prompt,
            "response": response,
            "metadata": {
                "model": "llama3.2:1b",
                "embedding_model": "embeddinggemma"
            }
        }
    )

    # Insert point into collection
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=[point]
    )

    print("Embedding stored successfully!")
    print("Point ID:", point_id)

    return point_id


def search_similar_prompt(query: str, limit: int = 5):
    """
    Search Qdrant for semantically similar prompts.
    """

    # Convert query into embedding vector
    query_vector = generate_embedding(query)

    # Search Qdrant collection
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=limit,
        with_payload=True
    ).points

    print("\nSearch Query:", query)
    print("\nSimilar Results:")

    for result in results:
        print("\nPrompt:", result.payload["prompt"])
        print("Response:", result.payload["response"])
        print("Similarity Score:", result.score)

    return results

if __name__ == "__main__":

    check_connection()

    create_collection()

    # Test 1: Exact same prompt
    print("\n========== TEST 1 ==========")
    search_similar_prompt(
        "What is Machine Learning?"
    )

    # Test 2: Similar meaning
    print("\n========== TEST 2 ==========")
    search_similar_prompt(
        "Explain machine learning"
    )

    # Test 3: Unrelated prompt
    print("\n========== TEST 3 ==========")
    search_similar_prompt(
        "How to cook biryani?"
    )
