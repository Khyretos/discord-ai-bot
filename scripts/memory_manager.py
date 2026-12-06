import asyncio
import logging
from datetime import datetime
from typing import Any, Dict, List

import chromadb
import tiktoken
from chromadb.utils import embedding_functions

logger = logging.getLogger(__name__)


class MemoryManager:
    def __init__(
        self,
        collection_name: str,
        embedder_config: Dict[str, Any],
        persist_dir: str = "./chroma_memory",
    ):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.embedding_fn = self._create_embedder(embedder_config)
        self.collection = self.client.get_or_create_collection(
            name=collection_name, embedding_function=self.embedding_fn
        )
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

    def _create_embedder(self, config):
        provider = config.get("provider", "sentence-transformers").lower()
        if provider == "sentence-transformers":
            return embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=config.get("model", "all-MiniLM-L6-v2")
            )
        elif provider == "ollama":
            return embedding_functions.OllamaEmbeddingFunction(
                model_name=config.get("model", "nomic-embed-text"),
                url=config.get("url", "http://localhost:11434/api/embeddings"),
            )
        elif provider == "openai-compatible":
            return embedding_functions.OpenAIEmbeddingFunction(
                api_key=config.get("api_key", ""),
                api_base=config.get("api_base", "http://localhost:8080/v1"),
                model_name=config.get("model", "text-embedding-ada-002"),
            )
        else:
            return embedding_functions.SentenceTransformerEmbeddingFunction()

    async def add_summary(
        self, thread_id: int, summary_text: str, metadata: dict = None
    ):
        """Store a conversation summary in vector DB (async wrapper)."""
        metadata = metadata or {}
        metadata["thread_id"] = thread_id
        metadata["timestamp"] = datetime.utcnow().isoformat()
        doc_id = f"{thread_id}_{metadata['timestamp']}"
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None,
            lambda: self.collection.add(
                documents=[summary_text], ids=[doc_id], metadatas=[metadata]
            ),
        )
        logger.info(f"Added summary for thread {thread_id}")

    async def query_relevant_summaries(
        self, thread_id: int, query_text: str, n_results: int = 3
    ) -> List[str]:
        """Retrieve summaries relevant to the current context (async wrapper)."""
        loop = asyncio.get_event_loop()
        results = await loop.run_in_executor(
            None,
            lambda: self.collection.query(
                query_texts=[query_text],
                n_results=n_results,
                where={"thread_id": thread_id},
            ),
        )
        return results["documents"][0] if results["documents"] else []
