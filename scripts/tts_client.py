import logging
from typing import Optional

import aiohttp

logger = logging.getLogger(__name__)


class TTSClient:
    def __init__(
        self, api_base: str, api_key: Optional[str] = None, model: str = "default"
    ):
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.model = model

    async def synthesize(self, text: str) -> Optional[bytes]:
        """Convert text to speech and return audio bytes (MP3)."""
        # Adjust endpoint and payload based on your TTS provider (Kokoro, VoiceVox, etc.)
        url = f"{self.api_base}/v1/audio/speech"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "input": text,
            "voice": "default",  # configurable?
            "response_format": "mp3",
        }

        async with aiohttp.ClientSession() as session:
            try:
                async with session.post(url, json=payload, headers=headers) as resp:
                    if resp.status != 200:
                        logger.error(f"TTS error {resp.status}: {await resp.text()}")
                        return None
                    return await resp.read()
            except Exception as e:
                logger.error(f"TTS request failed: {e}")
                return None
