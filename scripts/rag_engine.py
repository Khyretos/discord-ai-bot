import logging
import os
from typing import Any, Dict, List, Optional

import chromadb
import tiktoken
from chromadb.utils import embedding_functions

logger = logging.getLogger(__name__)


class RAGEngine:
    def __init__(
        self,
        collection_name: str,
        embedder_config: Dict[str, Any],
        persist_directory: str = "./chroma_data",
    ):
        # Resolve relative path to absolute using script's directory
        if not os.path.isabs(persist_directory):
            base_dir = os.path.dirname(os.path.abspath(__file__))
            persist_directory = os.path.join(base_dir, persist_directory)

        # Ensure the directory exists and is writable
        os.makedirs(persist_directory, exist_ok=True)

        self.client = chromadb.PersistentClient(path=persist_directory)
        self.embedding_fn = self._create_embedder(embedder_config)
        self.collection = self.client.get_or_create_collection(
            name=collection_name, embedding_function=self.embedding_fn
        )
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        logger.info(
            f"RAG engine initialised with embedder: {embedder_config.get('provider')}"
        )

    def _create_embedder(self, config: Dict[str, Any]):
        """Factory method to create embedder from config."""
        provider = config.get("provider", "sentence-transformers").lower()

        if provider == "sentence-transformers":
            model = config.get("model", "all-MiniLM-L6-v2")
            logger.info(f"Using sentence-transformers with model: {model}")
            return embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=model
            )

        elif provider == "ollama":
            model = config.get("model", "nomic-embed-text")
            url = config.get("url", "http://localhost:11434/api/embeddings")
            logger.info(f"Using Ollama embedder with model: {model}, url: {url}")
            return embedding_functions.OllamaEmbeddingFunction(
                model_name=model, url=url
            )

        elif provider == "openai-compatible":
            # For any OpenAI-compatible API (local or cloud)
            api_key = config.get("api_key", "")
            api_base = config.get("api_base", "http://localhost:8080/v1")
            model = config.get("model", "text-embedding-ada-002")
            logger.info(
                f"Using OpenAI-compatible embedder at {api_base} with model: {model}"
            )
            return embedding_functions.OpenAIEmbeddingFunction(
                api_key=api_key, api_base=api_base, model_name=model
            )

        elif provider == "custom":
            custom_class = config.get("custom_class")
            if not custom_class:
                raise ValueError("Custom embedder requires 'custom_class' in config")
            logger.info("Using custom embedder")
            return custom_class(**config.get("custom_args", {}))

        else:
            logger.warning(
                f"Unknown embedder provider '{provider}', falling back to sentence-transformers"
            )
            return embedding_functions.SentenceTransformerEmbeddingFunction()

    def add_document(
        self,
        doc_id: str,
        text: str,
        metadata: Optional[dict] = None,
        thread_id: Optional[int] = None,
    ):
        """Split text into chunks and add to ChromaDB with thread_id in metadata."""
        chunks = self._split_text(text)
        ids = [f"{doc_id}_{i}" for i in range(len(chunks))]
        metadatas = []
        for i, chunk in enumerate(chunks):
            meta = metadata.copy() if metadata else {}
            if thread_id is not None:
                meta["thread_id"] = thread_id
            metadatas.append(meta)
        self.collection.add(documents=chunks, ids=ids, metadatas=metadatas)

    def _split_text(
        self, text: str, chunk_size: int = 500, overlap: int = 50
    ) -> List[str]:
        tokens = self.tokenizer.encode(text)
        chunks = []
        for i in range(0, len(tokens), chunk_size - overlap):
            chunk = tokens[i : i + chunk_size]
            chunks.append(self.tokenizer.decode(chunk))
        return chunks

    def query(
        self, question: str, thread_id: Optional[int] = None, n_results: int = 5
    ) -> List[str]:
        """
        Return the most relevant document chunks for the question.
        If thread_id is provided, only return chunks from that thread.
        """
        where_filter = {"thread_id": thread_id} if thread_id is not None else None
        results = self.collection.query(
            query_texts=[question], n_results=n_results, where=where_filter
        )
        docs = results.get("documents")
        if docs and len(docs) > 0 and docs[0]:
            return docs[0]
        return []
