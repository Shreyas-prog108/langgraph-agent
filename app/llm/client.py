"""OpenAI-compatible LLM client with stub fallback."""

import json
import re
from abc import ABC, abstractmethod
from typing import Any

import httpx

from app.config import Settings
from app.utils.logging import get_logger

logger = get_logger(__name__)


class LLMClient(ABC):
    @abstractmethod
    async def chat_completion(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
    ) -> str:
        pass


class OpenAICompatibleClient(LLMClient):
    """Client for OpenAI-compatible API endpoints."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.base_url = settings.llm_base_url.rstrip("/")
        self.api_key = settings.llm_api_key
        self.model = settings.llm_model
        self.timeout = settings.llm_timeout_seconds

    async def chat_completion(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
    ) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]


class StubLLMClient(LLMClient):
    """Rule-based stub for local demo without API key."""

    async def chat_completion(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
    ) -> str:
        user_msg = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        system_and_context = " ".join(m["content"] for m in messages if m["role"] != "user")

        # Memory extraction mode
        if "extract meaningful long-term memories" in system_and_context.lower():
            return self._extract_memories_stub(messages)

        # Summarization mode
        if "summarize the following conversation" in system_and_context.lower():
            return self._summarize_stub(messages)

        return self._chat_stub(user_msg, system_and_context)

    def _chat_stub(self, user_msg: str, context: str) -> str:
        lower = user_msg.lower()
        normalized = re.sub(r"[^a-z0-9\s]", " ", lower)

        # Name recall
        name_match = re.search(r"(?:my name is|i'm|i am)\s+([A-Z][a-z]+)", context, re.I)
        if any(q in lower for q in ["what's my name", "what is my name", "who am i"]):
            if name_match:
                return f"Your name is {name_match.group(1)}."
            return "I don't have your name stored in my memories yet."

        # Study/learning recall
        if any(q in lower for q in ["what am i studying", "what am i learning", "what do i study"]):
            if "machine learning" in context.lower():
                return "You're learning machine learning."
            if "python" in context.lower() and "learning" in context.lower():
                return "You're learning Python."
            study_match = re.search(
                r"(?:learning|studying|preparing for)\s+(.+?)(?:\.|$)",
                context,
                re.I,
            )
            if study_match:
                return f"You're {study_match.group(0).strip()}."
            return "I don't have information about what you're studying."

        # Favorite language
        if "favorite language" in lower or "favourite language" in lower:
            if "python" in context.lower():
                return "Your favorite language is Python."
            return "I don't know your favorite programming language yet."

        # Generic memory-aware responses
        if "interview" in context.lower() and "interview" in lower:
            return "Yes, I remember you're preparing for AI interviews. How can I help you prepare?"

        if name_match and any(g in lower for g in ["hello", "hi", "hey"]):
            return f"Hello {name_match.group(1)}! How can I help you today?"

        if any(greeting in normalized.split() for greeting in ["hello", "hi", "hey", "hii"]):
            return "Hello! How can I help you today?"

        if any(phrase in normalized for phrase in ["kaise ho", "how are you", "how r you"]):
            return "Main theek hoon. Stub mode mein hoon, but I can still help with this memory demo."

        return (
            "I'm running in stub mode (no LLM API key configured). "
            "I can still remember facts you share — try telling me about yourself!"
        )

    def _extract_memories_stub(self, messages: list[dict[str, str]]) -> str:
        conversation = messages[-1]["content"] if messages else ""
        memories: list[dict[str, Any]] = []

        patterns = [
            (r"my name is\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)", "My name is {0}.", 0.9),
            (r"i am a\s+(.+?)(?:\.|$)", "I am a {0}.", 0.8),
            (r"i'm a\s+(.+?)(?:\.|$)", "I am a {0}.", 0.8),
            (r"my favorite language is\s+(\w+)", "My favorite language is {0}.", 0.7),
            (r"my favourite language is\s+(\w+)", "My favorite language is {0}.", 0.7),
            (r"i am learning\s+(.+?)(?:\.|$)", "I am learning {0}.", 0.8),
            (r"i'm learning\s+(.+?)(?:\.|$)", "I am learning {0}.", 0.8),
            (r"preparing for\s+(.+?)(?:\.|$)", "I am preparing for {0}.", 0.85),
            (r"i work on\s+(.+?)(?:\.|$)", "I work on {0}.", 0.75),
        ]

        for pattern, template, importance in patterns:
            match = re.search(pattern, conversation, re.I)
            if match:
                memories.append(
                    {
                        "memory_text": template.format(match.group(1).strip()),
                        "importance_score": importance,
                    }
                )

        return json.dumps(memories)

    def _summarize_stub(self, messages: list[dict[str, str]]) -> str:
        conversation = messages[-1]["content"] if messages else ""
        lines = [ln.strip() for ln in conversation.split("\n") if ln.strip()]
        if not lines:
            return "No significant conversation to summarize."
        key_points = lines[:5]
        return "The user discussed: " + "; ".join(key_points[:3]) + "."


def create_llm_client(settings: Settings) -> LLMClient:
    if settings.use_stub_llm:
        logger.info("Using stub LLM client (no API key configured)")
        return StubLLMClient()
    return OpenAICompatibleClient(settings)
