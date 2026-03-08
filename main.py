"""
main.py
FastAPI backend for the Retail AI Internal Assistant.
Exposes /chat endpoint and dashboard summary endpoint.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import asyncio

from data_service import route_intent, get_dashboard_summary, get_low_performing_store
from ai_service import generate_response, check_ollama_status

app = FastAPI(
    title="Retail AI Assistant API",
    description="Internal AI assistant for Apparel Group executives",
    version="1.0.0",
)

# Allow frontend (Vite dev server) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Request / Response Models ---

class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    answer: str
    intent: str
    data: dict
    alerts: list[str] = []


# --- Endpoints ---

@app.get("/")
def root():
    return {"status": "Retail AI Assistant is running", "version": "1.0.0"}


@app.get("/health")
def health():
    """Check if backend and Ollama are operational."""
    ollama = check_ollama_status()
    return {
        "backend": "ok",
        "ollama_running": ollama["running"],
        "available_models": ollama["models"],
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Main chat endpoint.
    1. Route intent and pull structured data
    2. Send to Ollama for narrative generation
    3. Return AI response + raw data + any alerts
    """
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    # Step 1: Detect intent and get structured data
    routed = route_intent(request.message)
    intent = routed["intent"]
    data = routed["data"]

    # Step 2: Check for alerts (sales drops > 30%)
    alerts = []
    try:
        worst = get_low_performing_store()
        if worst["alert"]:
            alerts.append(
                f"⚠️ Sales dropped {abs(worst['drop_pct'])}% at {worst['worst_store']} — immediate attention needed."
            )
    except Exception:
        pass

    # Step 3: Generate AI narrative via Ollama
    ai_answer = await generate_response(request.message, intent, data)

    return ChatResponse(
        answer=ai_answer,
        intent=intent,
        data=data,
        alerts=alerts,
    )


@app.get("/dashboard")
def dashboard():
    """Return executive dashboard summary data."""
    try:
        summary = get_dashboard_summary()
        return summary
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/suggestions")
def suggestions():
    """Return example questions the user can ask."""
    return {
        "suggestions": [
            "What are today's total sales?",
            "Which store is performing poorly?",
            "Compare today and yesterday sales",
            "Which products need restocking?",
            "Show the top performing stores today",
            "Give me an executive dashboard summary",
        ]
    }
