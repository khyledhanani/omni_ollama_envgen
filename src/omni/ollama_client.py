"""Ollama/OpenAI-compatible LLM client with retries and exponential backoff.

Supports both:
- Ollama Python SDK client.chat(stream=True)
- OpenAI-compatible API (/v1/chat/completions)
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from http.client import RemoteDisconnected
from typing import Any

import requests

from omni.config import get_config

try:
    from ollama import Client as OllamaSDKClient
except ImportError:
    OllamaSDKClient = None

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """Response from the LLM."""

    text: str
    raw_response: dict[str, Any]
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class LLMClient:
    """Client for Ollama/OpenAI-compatible LLM APIs."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: int | None = None,
        max_retries: int | None = None,
        use_openai_api: bool | None = None,
        api_key: str | None = None,
    ):
        """Initialize the client.

        Args:
            base_url: Base URL for the API.
            model: Model name to use.
            timeout: Request timeout in seconds.
            max_retries: Maximum retry attempts.
            use_openai_api: Use OpenAI-compatible API format.
            api_key: API key for OpenAI-compatible endpoints.
        """
        config = get_config()

        self.base_url = self._normalize_base_url(base_url or config.ollama_base_url)
        self.model = model or config.ollama_model
        self.timeout = timeout or config.ollama_timeout
        self.max_retries = max_retries or config.ollama_max_retries
        self.use_openai_api = (
            use_openai_api if use_openai_api is not None else config.use_openai_api
        )
        self.api_key = api_key or config.openai_api_key
        self._ollama_client = None

        if not self.use_openai_api:
            if OllamaSDKClient is None:
                raise RuntimeError(
                    "The 'ollama' Python package is required for Ollama native mode. "
                    "Install dependencies and retry."
                )

            headers = {}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            self._ollama_client = OllamaSDKClient(
                host=self.base_url,
                headers=headers,
            )

    @staticmethod
    def _normalize_base_url(base_url: str) -> str:
        """Normalize legacy endpoints to current supported URLs."""
        normalized = base_url.rstrip("/")
        if normalized == "https://api.ollama.com":
            logger.warning(
                "Detected legacy Ollama Cloud base URL https://api.ollama.com; "
                "switching to https://ollama.com."
            )
            return "https://ollama.com"
        return normalized

    @staticmethod
    def _is_remote_disconnect_error(error: Exception) -> bool:
        """Detect connection-aborted errors caused by server disconnects."""
        if isinstance(error, RemoteDisconnected):
            return True
        return any(isinstance(arg, RemoteDisconnected) for arg in getattr(error, "args", ()))

    def _retry_hint(self, error: Exception) -> str:
        """Return concise troubleshooting hints for common request failures."""
        if isinstance(error, requests.exceptions.Timeout):
            return (
                f" Request timed out after {self.timeout}s. "
                "Increase OLLAMA_TIMEOUT for large cloud models."
            )

        if isinstance(error, requests.exceptions.ConnectionError):
            if self._is_remote_disconnect_error(error):
                return (
                    " Remote endpoint closed the connection without a response. "
                    "Check OLLAMA_BASE_URL, model availability, and API key."
                )
            return " Connection failed. Verify network/DNS and OLLAMA_BASE_URL."

        return ""

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        json_mode: bool = False,
        temperature: float = 0.7,
        max_tokens: int = 16384,
    ) -> LLMResponse:
        """Generate text from a prompt.

        Args:
            prompt: The user prompt.
            system_prompt: Optional system prompt.
            json_mode: Request JSON-only output.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.

        Returns:
            LLMResponse with the generated text.

        Raises:
            RuntimeError: If all retries fail.
        """
        last_error: Exception | None = None

        for attempt in range(self.max_retries):
            try:
                if self.use_openai_api:
                    return self._generate_openai(
                        prompt, system_prompt, json_mode, temperature, max_tokens
                    )
                else:
                    return self._generate_ollama(
                        prompt, system_prompt, json_mode, temperature, max_tokens
                    )
            except Exception as e:
                last_error = e
                wait_time = 2**attempt  # Exponential backoff
                logger.warning(
                    f"LLM request failed (attempt {attempt + 1}/{self.max_retries}): {e}."
                    f"{self._retry_hint(e)} "
                    f"Retrying in {wait_time}s..."
                )
                time.sleep(wait_time)

        raise RuntimeError(f"All {self.max_retries} LLM requests failed. Last error: {last_error}")

    def _generate_ollama(
        self,
        prompt: str,
        system_prompt: str | None,
        json_mode: bool,
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        """Generate using Ollama Python SDK with streaming."""
        if self._ollama_client is None:
            raise RuntimeError("Ollama client is not initialized.")

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        options: dict[str, Any] = {
            "temperature": temperature,
            "num_predict": max_tokens,
        }

        chat_kwargs: dict[str, Any] = {
            "messages": messages,
            "stream": True,
            "options": options,
        }
        if json_mode:
            # In the Ollama SDK, JSON mode is a top-level chat argument.
            chat_kwargs["format"] = "json"

        stream = self._ollama_client.chat(self.model, **chat_kwargs)

        chunks: list[str] = []
        last_part: Any = {}
        for part in stream:
            last_part = part
            chunks.append(self._extract_chunk_content(part))

        data = self._to_dict(last_part)
        text = "".join(chunks)

        return LLMResponse(
            text=text,
            raw_response=data,
            model=self.model,
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
        )

    @staticmethod
    def _to_dict(part: Any) -> dict[str, Any]:
        """Convert SDK response parts to a dictionary."""
        if isinstance(part, dict):
            return part

        if hasattr(part, "dict") and callable(getattr(part, "dict")):
            maybe_dict = part.dict()
            if isinstance(maybe_dict, dict):
                return maybe_dict

        model_dump = getattr(part, "model_dump", None)
        if callable(model_dump):
            maybe_dict = model_dump()
            if isinstance(maybe_dict, dict):
                return maybe_dict
        return {}

    @classmethod
    def _extract_chunk_content(cls, part: Any) -> str:
        """Extract streamed message content from an SDK chunk."""
        try:
            message = part["message"]
            content = message["content"]
            if isinstance(content, str):
                return content
        except Exception:
            pass

        message_attr = getattr(part, "message", None)
        if message_attr is not None:
            content_attr = getattr(message_attr, "content", None)
            if isinstance(content_attr, str):
                return content_attr

        data = cls._to_dict(part)
        message = data.get("message")
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, str):
                return content
        elif message is not None:
            content = getattr(message, "content", None)
            if isinstance(content, str):
                return content
        return ""

    def _generate_openai(
        self,
        prompt: str,
        system_prompt: str | None,
        json_mode: bool,
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        """Generate using OpenAI-compatible API."""
        url = f"{self.base_url}/v1/chat/completions"

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        response = requests.post(url, json=payload, headers=headers, timeout=self.timeout)
        response.raise_for_status()

        data = response.json()
        text = data["choices"][0]["message"]["content"]

        usage = data.get("usage", {})

        return LLMResponse(
            text=text,
            raw_response=data,
            model=self.model,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )

    def generate_json(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ) -> dict[str, Any]:
        """Generate and parse JSON from a prompt.

        Attempts to use JSON mode if available, falls back to regex extraction.

        Args:
            prompt: The user prompt (should request JSON output).
            system_prompt: Optional system prompt.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.

        Returns:
            Parsed JSON dictionary.

        Raises:
            ValueError: If JSON parsing fails.
        """
        response = self.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            json_mode=True,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        return self._extract_json(response.text)

    def _extract_json(self, text: str) -> dict[str, Any]:
        """Extract JSON from text, handling markdown code blocks."""
        # Try direct parse first
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Try to extract from markdown code block
        json_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1).strip())
            except json.JSONDecodeError:
                pass

        # Try to find JSON object in text
        # Look for {...} pattern
        brace_match = re.search(r"\{[\s\S]*\}", text)
        if brace_match:
            try:
                return json.loads(brace_match.group(0))
            except json.JSONDecodeError:
                pass

        raise ValueError(f"Could not extract valid JSON from response: {text[:500]}...")


# Global client instance
_client: LLMClient | None = None


def get_client() -> LLMClient:
    """Get the global LLM client instance."""
    global _client
    if _client is None:
        _client = LLMClient()
    return _client


def set_client(client: LLMClient) -> None:
    """Set the global LLM client instance."""
    global _client
    _client = client


def generate(prompt: str, **kwargs) -> LLMResponse:
    """Generate text using the global client."""
    return get_client().generate(prompt, **kwargs)


def generate_json(prompt: str, **kwargs) -> dict[str, Any]:
    """Generate JSON using the global client."""
    return get_client().generate_json(prompt, **kwargs)
