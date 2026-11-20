
from app.embeddings.ollama_embeddings import generate_embedding


def cosine_similarity(vector_a, vector_b):
    dot_product = sum(
        a * b for a, b in zip(vector_a, vector_b)
    )

    magnitude_a = sum(a * a for a in vector_a) ** 0.5
    magnitude_b = sum(b * b for b in vector_b) ** 0.5

    return dot_product / (magnitude_a * magnitude_b)


if __name__ == "__main__":

    prompt1 = "What is Machine Learning?"
    prompt2 = "Explain machine learning"
    prompt3 = "How to cook biryani?"

    vector1 = generate_embedding(prompt1)
    vector2 = generate_embedding(prompt2)
    vector3 = generate_embedding(prompt3)

    similarity_1 = cosine_similarity(vector1, vector2)
    similarity_2 = cosine_similarity(vector1, vector3)

    print("Similar prompts score:", similarity_1)
    print("Unrelated prompts score:", similarity_2)
