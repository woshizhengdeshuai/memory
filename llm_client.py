"""Small OpenAI-compatible chat client used across the project."""
from __future__ import annotations

import os
from typing import List

import requests
from config import API_BASE_URL, API_KEY, API_MODEL, API_TIMEOUT


class LLMClient:
    def __init__(self):
        self.base_url = os.getenv(
            "CHAT_API_BASE_URL",
            os.getenv(
                "API_BASE_URL",
                os.getenv("SENTIMENT_API_BASE_URL", API_BASE_URL),
            ),
        ).rstrip("/")
        self.api_key = os.getenv(
            "CHAT_API_KEY",
            os.getenv(
                "API_KEY",
                os.getenv("OPENROUTER_API_KEY", API_KEY),
            ),
        ).strip()
        self.model = os.getenv(
            "CHAT_API_MODEL",
            os.getenv(
                "API_MODEL",
                os.getenv("OPENROUTER_CHAT_MODEL", API_MODEL),
            ),
        )
        self.timeout = int(os.getenv("CHAT_API_TIMEOUT", os.getenv("API_TIMEOUT", str(API_TIMEOUT))))
        self.enabled = os.getenv("CHAT_API_ENABLED", "1") == "1" and bool(self.api_key)

    @property
    def available(self) -> bool:
        return self.enabled

    def chat(self, messages: List[dict], temperature: float = 0.2) -> str:
        if not self.available:
            raise RuntimeError("chat api is disabled")

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "temperature": temperature,
            "messages": messages,
        }
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"].strip()
