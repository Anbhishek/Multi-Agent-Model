from functools import lru_cache
from typing import Any
from langchain_google_genai import ChatGoogleGenerativeAI
from app.config import get_settings


def extract_message_text(response: Any) -> str:
    """Extract clean plain text from LangChain/Gemini response objects or block lists."""
    if response is None:
        return ""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                if block.strip():
                    parts.append(block.strip())
            elif isinstance(block, dict):
                block_type = block.get("type", "")
                if block_type == "thinking":
                    continue
                text = block.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
        if parts:
            return "\n".join(parts)
    text_attr = getattr(response, "text", None)
    if isinstance(text_attr, str) and text_attr.strip():
        return text_attr.strip()
    return str(content).strip()


@lru_cache
def get_llm() -> ChatGoogleGenerativeAI:
    settings = get_settings()
    if not settings.gemini_api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Add your Gemini API key to backend/.env."
        )
    kwargs: dict[str, Any] = {
        "model": settings.gemini_model,
        "google_api_key": settings.gemini_api_key,
        "max_retries": 2,
    }
    if "3.5" not in settings.gemini_model:
        kwargs["temperature"] = 0.2
    return ChatGoogleGenerativeAI(**kwargs)
