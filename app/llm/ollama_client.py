
import os
import httpx

from dotenv import load_dotenv


# Load environment variables
load_dotenv()

OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://localhost:11434"
)

LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "llama3.2:1b"
)


def generate_llm_response(prompt: str) -> str:
    """
    Generate a response using the local Ollama LLM.
    """

    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty")

    url = f"{OLLAMA_URL}/api/generate"

    payload = {
        "model": LLM_MODEL,
        "prompt": prompt,
        "stream": False
    }

    response = httpx.post(
        url,
        json=payload,
        timeout=120.0
    )

    response.raise_for_status()

    result = response.json()

    return result["response"]


if __name__ == "__main__":

    test_prompt = "What is Artificial Intelligence?"

    print("Connecting to Ollama...")
    print("Model:", LLM_MODEL)

    answer = generate_llm_response(test_prompt)

    print("\nGenerated Response:")
    print(answer)
