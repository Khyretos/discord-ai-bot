import asyncio
import json
import logging
from typing import Any, Dict, List, Optional

import aiohttp

logger = logging.getLogger(__name__)


class OpenAIClient:
    def __init__(
        self,
        api_base: str,
        api_key: str,
        model: str,
        timeout: int = 120,
        disable_thinking: bool = True,
    ):
        self.api_base = api_base.rstrip("/")
        self.disable_thinking = disable_thinking
        self.api_key = api_key
        self.model = model
        self.timeout = aiohttp.ClientTimeout(total=timeout)
        self._session = None

    async def _get_session(self):
        """Return a session, creating it if needed or if closed."""
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=self.timeout)
        return self._session

    async def close(self):
        """Close the session if open."""
        if self._session and not self._session.closed:
            await self._session.close()

    async def chat_completion(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 500,
        model: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        url = f"{self.api_base}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model or self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            **kwargs,
        }
        # Qwen3-style models think by default; OVMS takes this switch through
        # chat_template_kwargs. Callers can still override it per request.
        if self.disable_thinking and "chat_template_kwargs" not in kwargs:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        logger.debug(f"OpenAI request to {url}:\n{json.dumps(payload, indent=2)}")

        session = await self._get_session()
        try:
            async with session.post(url, json=payload, headers=headers) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    logger.error(f"OpenAI API error {resp.status}: {text}")
                    raise Exception(f"API error: {resp.status}")
                response_json = await resp.json()
                logger.debug(f"OpenAI response:\n{json.dumps(response_json, indent=2)}")
                return response_json
        except asyncio.TimeoutError:
            logger.error("OpenAI request timed out")
            raise Exception("AI request timed out")
