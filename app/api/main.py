
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.cache.semantic_cache import (
    get_response,
    get_cache_statistics
)


# ==========================================
# 1. INITIALIZE FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="Semantic Caching Layer for LLM APIs",
    description="A lightweight semantic caching proxy using Ollama and Qdrant",
    version="1.0.0"
)


# ==========================================
# 2. REQUEST SCHEMA
# ==========================================

class GenerateRequest(BaseModel):

    prompt: str = Field(
        ...,
        min_length=1,
        description="User prompt for the LLM"
    )


# ==========================================
# 3. RESPONSE SCHEMA
# ==========================================

class GenerateResponse(BaseModel):

    cache_status: str
    response: str
    similarity: float | None = None
    point_id: str | int | None = None


# ==========================================
# 4. ROOT ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {
        "message": "Semantic Caching API is running",
        "status": "active"
    }


# ==========================================
# 5. GENERATE ENDPOINT
# ==========================================

@app.post("/generate", response_model=GenerateResponse)
def generate(request: GenerateRequest):

    try:

        result = get_response(request.prompt)

        return result

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:

        raise HTTPException(
            status_code=503,
            detail=f"Backend processing failed: {str(error)}"
        )


# ==========================================
# 6. CACHE STATISTICS ENDPOINT
# ==========================================

@app.get("/stats")
def cache_statistics():

    try:

        return get_cache_statistics()

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Unable to retrieve cache statistics: {str(error)}"
        )
