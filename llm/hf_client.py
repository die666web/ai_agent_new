from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.prompts import PromptTemplate
from openai import OpenAI


class OpenRouterLLM:
    def __init__(
        self,
        model: str,
        api_key: str | None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = (
            OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
            if api_key
            else None
        )

    def _extract_chat_content(self, response: Any) -> str:
        choices = getattr(response, "choices", None)
        if choices:
            first_choice = choices[0]
            message = getattr(first_choice, "message", None)
            content = getattr(message, "content", None)
            if isinstance(content, str):
                return content

        if isinstance(response, dict):
            choices = response.get("choices", [])
            if choices and isinstance(choices[0], dict):
                message = choices[0].get("message", {})
                content = message.get("content")
                if isinstance(content, str):
                    return content

        return str(response)

    def complete(self, prompt: str, temperature: float | None = None) -> str:
        if self.client is None:
            return "{}"

        target_temp = temperature if temperature is not None else self.temperature

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=self.max_tokens,
                temperature=target_temp,
            )
            return self._extract_chat_content(response)
        except Exception:
            return "{}"

    def complete_from_template(
        self, template: PromptTemplate, variables: dict[str, Any], temperature: float | None = None
    ) -> str:
        prompt = template.format(**variables)
        return self.complete(prompt, temperature=temperature)


def parse_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\\s*", "", cleaned)
    cleaned = re.sub(r"\\s*```$", "", cleaned)
    try:
        value = json.loads(cleaned)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = cleaned[start : end + 1]
        try:
            value = json.loads(candidate)
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            return {}
    return {}


# Backward-compat alias for existing imports.
HuggingFaceLLM = OpenRouterLLM
