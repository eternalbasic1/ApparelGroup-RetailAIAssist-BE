"""
ai_service.py
Handles communication with the local Ollama LLM.
Builds structured prompts and returns AI-generated insights.
"""

import httpx
import json
from typing import Dict, Any

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3"  # Change to "mistral" if preferred

SYSTEM_PROMPT = """You are a sharp retail business analyst helping C-suite executives at Apparel Group — 
a major retail company operating brands like Skechers, Aldo, Crocs, Tommy Hilfiger, Nike, Adidas, Puma, and Zara 
across Dubai, Abu Dhabi, and Sharjah.

Your role:
- Analyze sales and inventory data provided to you
- Give clear, concise executive-level insights
- Highlight problems and opportunities
- Provide specific, actionable recommendations

Response format (always use this structure):
**Analysis:** [2-3 sentences explaining what the data shows]

**Key Insight:** [The most important business takeaway in 1-2 sentences]

**Recommendation:** [1-2 specific, actionable next steps]

Keep your tone confident, professional, and data-driven. Be direct — executives don't need fluff."""


def build_prompt(user_question: str, intent: str, data: Dict[str, Any]) -> str:
    """
    Construct a structured prompt combining the user question
    and the pre-analyzed data from pandas.
    """
    data_str = json.dumps(data, indent=2)

    return f"""User Question:
"{user_question}"

Detected Intent: {intent}

Data Analysis Result (from live company data):
{data_str}

Based on the above data, provide your executive analysis, key insight, and recommendation.
Be specific — use the actual store names, numbers, and percentages from the data."""


async def generate_response(user_question: str, intent: str, data: Dict[str, Any]) -> str:
    """
    Send the prompt to Ollama and return the LLM's response.
    Uses httpx async client for non-blocking calls.
    """
    prompt = build_prompt(user_question, intent, data)
    full_prompt = f"{SYSTEM_PROMPT}\n\n{prompt}"

    payload = {
        "model": MODEL,
        "prompt": full_prompt,
        "stream": False,
        "options": {
            "temperature": 0.3,   # Low temp for consistent business analysis
            "num_predict": 400,   # Keep responses concise
        }
    }

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(OLLAMA_URL, json=payload)
            response.raise_for_status()
            result = response.json()
            return result.get("response", "No response from model.")

    except httpx.ConnectError:
        return (
            "⚠️ **Ollama is not running.** Please start Ollama and ensure the model is downloaded:\n\n"
            "```\nollama run llama3\n```\n\n"
            "**Data Analysis (without AI narrative):**\n\n"
            f"```json\n{json.dumps(data, indent=2)}\n```"
        )
    except httpx.TimeoutException:
        return "⚠️ The AI model took too long to respond. Try again or use a smaller model like `mistral`."
    except Exception as e:
        return f"⚠️ Error communicating with Ollama: {str(e)}"


def check_ollama_status() -> Dict[str, Any]:
    """Synchronous check if Ollama is running."""
    import httpx as _httpx
    try:
        r = _httpx.get("http://localhost:11434/api/tags", timeout=3.0)
        models = [m["name"] for m in r.json().get("models", [])]
        return {"running": True, "models": models}
    except Exception:
        return {"running": False, "models": []}
