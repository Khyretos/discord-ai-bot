import base64
import logging
from typing import Optional

import aiohttp

logger = logging.getLogger(__name__)


class StableDiffusionClient:
    def __init__(self, api_base: str, api_key: Optional[str] = None):
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key

    async def generate(
        self, prompt: str, negative_prompt: str = "", steps: int = 20, cfg: float = 7.0
    ) -> bytes:
        """
        Returns raw image bytes (PNG). Adjust endpoint for your SD backend.
        This example uses Automatic1111's API.
        """
        url = f"{self.api_base}/sdapi/v1/txt2img"
        payload = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "steps": steps,
            "cfg_scale": cfg,
            "width": 512,
            "height": 512,
            "sampler_index": "Euler a",
        }
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=payload, headers=headers) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    logger.error(f"SD API error: {text}")
                    raise Exception("Image generation failed")
                data = await resp.json()
                # data["images"] is a list of base64 strings
                img_base64 = data["images"][0]
                return base64.b64decode(img_base64)
