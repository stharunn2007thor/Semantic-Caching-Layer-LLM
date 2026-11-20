
import os
import httpx
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Ollama configuration
OLLAMA_URL = os.getenv("OLLAMA_URL")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")


def generate_embedding(text: str) -> list[float]:

    if not text or not text.strip():
        raise ValueError("Input text cannot be empty")

    url = f"{OLLAMA_URL}/api/embed"

    payload = {
        "model": EMBEDDING_MODEL,
        "input": text
    }

    response = httpx.post(
        url,
        json=payload,
        timeout=60.0
    )

    response.raise_for_status()

    result = response.json()

    embedding = result["embeddings"][0]

    return embedding


# Test the embedding function
if __name__ == "__main__":

    prompt = "What is Machine Learning?"

    vector = generate_embedding(prompt)

    print("\nPrompt:", prompt)
    print("Vector dimensions:", len(vector))
    print("First 10 values:", vector[:10])
