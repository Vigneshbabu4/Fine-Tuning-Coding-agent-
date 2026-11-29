
import requests

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="Vignesh AI Coding Mentor")

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ollama Configuration
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
MODEL_NAME = "phi"

print("⚡ VB AI Coding Mentor - Ollama Phi Model")

class Question(BaseModel):
    prompt: str

@app.get("/")
def health():
    return {
        "status": "ok",
        "application": "Vignesh AI Coding Mentor",
        "model": MODEL_NAME
    }

@app.post("/ask")
def ask(data: Question):

    try:
        payload = {
            "model": MODEL_NAME,
            "prompt": data.prompt,
            "stream": False,
            "options": {
                "temperature": 0.2,
                "top_p": 0.9
            }
        }

        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=120
        )

        response.raise_for_status()

        result = response.json()

        answer = result.get("response", "").strip()

        if not answer:
            raise HTTPException(
                status_code=502,
                detail="Ollama returned an empty response"
            )

        return {
            "response": answer,
            "model": MODEL_NAME
        }

    except requests.exceptions.ConnectionError:
        raise HTTPException(
            status_code=503,
            detail="Ollama is not running. Please start Ollama."
        )

    except requests.exceptions.Timeout:
        raise HTTPException(
            status_code=504,
            detail="AI model response timed out."
        )

    except requests.exceptions.RequestException as e:
        raise HTTPException(
            status_code=502,
            detail=str(e)
        )
