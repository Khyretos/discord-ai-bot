import asyncio
import logging
from typing import List, Optional, Union

import aiohttp
import numpy as np

logger = logging.getLogger(__name__)


class ResponseClassifier:
    """
    Scores a response given a context (user message + last AI response).
    Uses either a local cross‑encoder or an API.
    """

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
        self.classifier = None
        self._init_model()

    def _init_model(self):
        if self.provider in ["sentence-transformers", "cross-encoder"]:
            try:
                from sentence_transformers import CrossEncoder

                self.classifier = CrossEncoder(self.model, max_length=512)
                self._predict = self._predict_crossencoder
                logger.info(f"Loaded cross-encoder model: {self.model}")
            except ImportError:
                raise ImportError(
                    "sentence-transformers not installed. Run `pip install sentence-transformers`"
                )
        elif self.provider == "openai-compatible":
            self._predict = self._predict_openai
            logger.info(f"Using OpenAI-compatible classifier with model: {self.model}")
        elif self.provider == "ollama":
            self._predict = self._predict_ollama
            logger.info(
                f"Using Ollama embeddings for classification with model: {self.model}"
            )
        else:
            raise ValueError(f"Unknown classifier provider: {self.provider}")

    async def score(self, context: str, response: str) -> float:
        """
        Return a score between 0 and 1 indicating how well the response
        follows logically from the context.
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, self._predict_crossencoder, context, response
        )

    def _predict_crossencoder(self, context: str, response: str) -> float:
        # Many cross‑encoders output a relevance score, or for NLI models we can get probabilities.
        # We'll assume the model outputs a single logit (like for NLI) that we can convert to probability.
        # For cross‑encoders used for reranking, they output a relevance score (e.g., 0..1). We'll just use that.
        # If you use an NLI model like cross-encoder/nli-deberta-v3-small, it returns logits for three classes.
        # We'll map entailment logit to probability via softmax.
        # For simplicity, we'll use the model's predict method and if it returns a single value, use it directly.
        # If it returns multiple, we assume index 0 is entailment.
        scores = self.classifier.predict([(context, response)])
        if isinstance(scores, list) and len(scores) == 1:
            if isinstance(scores[0], (list, np.ndarray)):
                # multiple logits (e.g., NLI) – convert to probability of entailment
                probs = np.exp(scores[0]) / np.sum(np.exp(scores[0]))
                return float(probs[0])  # assume entailment is first
            else:
                # single value
                return float(scores[0])
        return 0.0

    async def _predict_openai(self, context: str, response: str) -> float:
        prompt = (
            f"On a scale from 0 to 10, how well does the following response logically follow from the conversation context? "
            f"Answer with a number only.\n\nContext: {context}\n\nResponse: {response}\nScore:"
        )
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 5,
            "temperature": 0.0,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        url = f"{self.api_base}/chat/completions"
        async with aiohttp.ClientSession() as session:
            try:
                async with session.post(url, json=payload, headers=headers) as resp:
                    if resp.status != 200:
                        logger.error(f"OpenAI classifier error: {await resp.text()}")
                        return 0.0
                    data = await resp.json()
                    score_text = data["choices"][0]["message"]["content"].strip()
                    try:
                        score = float(score_text) / 10.0
                        return min(max(score, 0.0), 1.0)
                    except ValueError:
                        return 0.0
            except Exception as e:
                logger.error(f"OpenAI classifier request failed: {e}")
                return 0.0

    async def _predict_ollama(self, context: str, response: str) -> float:
        # Use embeddings and cosine similarity (very rough)
        import aiohttp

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

        async with aiohttp.ClientSession() as session:
            ctx_emb = await get_embedding(session, context)
            resp_emb = await get_embedding(session, response)
            if ctx_emb is not None and resp_emb is not None:
                similarity = np.dot(ctx_emb, resp_emb) / (
                    np.linalg.norm(ctx_emb) * np.linalg.norm(resp_emb)
                )
                # map from [-1,1] to [0,1]
                return (float(similarity) + 1) / 2
            return 0.0
