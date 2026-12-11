"""RAG module: embeddings, ChromaDB, BM25, hybrid search, reranking, Groq LLM, and verification."""

from app.rag.bm25_store import BM25KeywordSearcher, tokenize_text
from app.rag.chat_memory import (
    ChatMemoryStore,
    ConversationNotFoundError,
    InvalidConversationIdError,
    get_chat_memory_store,
    validate_conversation_id,
)
from app.rag.context_builder import BuiltContext, build_context
from app.rag.embeddings import (
    EmbeddingError,
    EmbeddingService,
    get_embedding_service,
    resolve_embedding_device,
)
from app.rag.hybrid_retriever import hybrid_retrieve, reciprocal_rank_fusion
from app.rag.indexing_service import (
    delete_document_index,
    get_indexing_status,
    index_all_documents,
    index_document,
)
from app.rag.llm import (
    GroqLLMService,
    LLMAuthenticationError,
    LLMConnectionError,
    LLMError,
    LLMModelUnavailableError,
    LLMRateLimitError,
    LLMTimeoutError,
    MissingAPIKeyError,
    get_llm_service,
)
from app.rag.pipeline import (
    DOCUMIND_SYSTEM_PROMPT,
    NO_ANSWER_MESSAGE,
    NoIndexedDocumentsError,
    answer_question,
    get_llm_status,
)
from app.rag.query_transformer import TransformedQuery, normalize_query, transform_query
from app.rag.reranker import CrossEncoderReranker, get_reranker
from app.rag.retrieval_service import (
    get_indexed_document_chunks,
    get_vector_store_stats,
    search_documents,
)
from app.rag.vector_store import ChromaVectorStore, VectorStoreError, get_vector_store
from app.rag.verifier import verify_answer

__all__ = [
    "BM25KeywordSearcher",
    "BuiltContext",
    "ChatMemoryStore",
    "ChromaVectorStore",
    "ConversationNotFoundError",
    "CrossEncoderReranker",
    "DOCUMIND_SYSTEM_PROMPT",
    "EmbeddingError",
    "EmbeddingService",
    "GroqLLMService",
    "InvalidConversationIdError",
    "LLMAuthenticationError",
    "LLMConnectionError",
    "LLMError",
    "LLMModelUnavailableError",
    "LLMRateLimitError",
    "LLMTimeoutError",
    "MissingAPIKeyError",
    "NO_ANSWER_MESSAGE",
    "NoIndexedDocumentsError",
    "TransformedQuery",
    "VectorStoreError",
    "answer_question",
    "build_context",
    "delete_document_index",
    "get_chat_memory_store",
    "get_embedding_service",
    "get_indexed_document_chunks",
    "get_indexing_status",
    "get_llm_service",
    "get_llm_status",
    "get_reranker",
    "get_vector_store",
    "get_vector_store_stats",
    "hybrid_retrieve",
    "index_all_documents",
    "index_document",
    "normalize_query",
    "reciprocal_rank_fusion",
    "resolve_embedding_device",
    "search_documents",
    "tokenize_text",
    "transform_query",
    "validate_conversation_id",
    "verify_answer",
]
