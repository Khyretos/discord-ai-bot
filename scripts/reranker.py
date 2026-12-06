import asyncio
import logging
from typing import List, Optional, Union

import numpy as np

logger = logging.getLogger(__name__)


class Reranker:
    def __init__(
        self,
        provider: str,
        model: str,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        self.provider = provider.lower()
        self.model = model
        self.api_base = api_base.rstrip("/") if api_base else None
        self.api_key = api_key
        self.model_obj = None
        self._init_model()

    def _init_model(self):
        if self.provider in ["sentence-transformers", "cross-encoder"]:
            try:
                from sentence_transformers import CrossEncoder

                self.model_obj = CrossEncoder(self.model, max_length=512)
                self._predict = self._predict_crossencoder
                logger.info(f"Loaded cross-encoder model: {self.model}")
            except ImportError:
                raise ImportError(
                    "sentence-transformers not installed. Run `pip install sentence-transformers`"
                )
        elif self.provider == "openai-compatible":
            # Use chat completion to get a relevance score
            self._predict = self._predict_openai
            logger.info(f"Using OpenAI-compatible reranker with model: {self.model}")
        elif self.provider == "ollama":
            # Use embeddings and cosine similarity
            self._predict = self._predict_ollama
            logger.info(
                f"Using Ollama embeddings for reranking with model: {self.model}"
            )
        else:
            raise ValueError(f"Unknown reranker provider: {self.provider}")

    async def predict(self, pairs: List[List[str]]) -> List[float]:
        """Score a list of (query, document) pairs. Returns list of floats."""
        if self.provider in ["sentence-transformers", "cross-encoder"]:
            # Run synchronous model in executor to avoid blocking
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, self._predict, pairs)
        else:
            return await self._predict(pairs)

    def _predict_crossencoder(self, pairs: List[List[str]]) -> List[float]:
        return self.model_obj.predict(pairs).tolist()

    async def _predict_openai(self, pairs: List[List[str]]) -> List[float]:
        import aiohttp

        scores = []
        async with aiohttp.ClientSession() as session:
            for query, doc in pairs:
                prompt = f"On a scale from 0 to 10, how relevant is the following document to the query?\nQuery: {query}\nDocument: {doc}\nScore:"
                payload = {
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 5,
                    "temperature": 0.0,
                }
                headers = (
                    {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
                )
                url = f"{self.api_base}/chat/completions"
                try:
                    async with session.post(url, json=payload, headers=headers) as resp:
                        if resp.status != 200:
                            logger.error(f"OpenAI rerank error: {await resp.text()}")
                            scores.append(0.0)
                        else:
                            data = await resp.json()
                            score_text = data["choices"][0]["message"][
                                "content"
                            ].strip()
                            try:
                                score = float(score_text)
                            except ValueError:
                                score = 0.0
                            scores.append(score)
                except Exception as e:
                    logger.error(f"OpenAI rerank request failed: {e}")
                    scores.append(0.0)
        return scores

    async def _predict_ollama(self, pairs: List[List[str]]) -> List[float]:
        import aiohttp
        import numpy as np

        async def get_embedding(session, text: str):
            url = f"{self.api_base}/api/embeddings"
            payload = {"model": self.model, "prompt": text}
            try:
                async with session.post(url, json=payload) as resp:
                    if resp.status != 200:
                        logger.error(f"Ollama embedding error: {await resp.text()}")
                        return None
                    data = await resp.json()
                    return data["embedding"]
            except Exception as e:
                logger.error(f"Ollama request failed: {e}")
                return None

        scores = []
        async with aiohttp.ClientSession() as session:
            for query, doc in pairs:
                q_emb = await get_embedding(session, query)
                d_emb = await get_embedding(session, doc)
                if q_emb is not None and d_emb is not None:
                    score = np.dot(q_emb, d_emb) / (
                        np.linalg.norm(q_emb) * np.linalg.norm(d_emb)
                    )
                    scores.append(float(score))
                else:
                    scores.append(0.0)
        return scores
