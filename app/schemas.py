"""Pydantic schemas for DocuMind AI document ingestion and API responses."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field

ExtractionStatus = Literal["success", "empty", "ocr_required", "failed"]
DocumentStatus = Literal["processed", "ocr_required", "empty", "failed", "duplicate"]
IndexingStatus = Literal["not_indexed", "indexed", "failed"]
ExtractionQuality = Literal["high", "medium", "low", "none"]


class ExtractionResult(BaseModel):
    """Consistent extraction output structure across all supported file formats."""

    document_id: str
    document_name: str
    file_type: str
    extracted_text: str = ""
    page_number: Optional[int] = None
    sheet_name: Optional[str] = None
    extraction_status: ExtractionStatus
    error_message: Optional[str] = None
    ocr_applied: bool = False


class TextChunk(BaseModel):
    """Chunk representation preserving source document and structural metadata."""

    chunk_id: str
    document_id: str
    document_name: str
    file_type: str
    chunk_index: int = Field(..., ge=0)
    chunk_text: str
    page_number: Optional[int] = None
    sheet_name: Optional[str] = None


class DocumentSummary(BaseModel):
    """Public document metadata and processing summary (no internal server paths)."""

    document_id: str
    document_name: str
    file_type: str
    file_size_bytes: int = Field(..., ge=0)
    uploaded_at: datetime
    status: DocumentStatus
    extraction_status: ExtractionStatus
    error_message: Optional[str] = None
    ocr_applied: bool = False
    page_count: Optional[int] = None
    sheet_names: list[str] = Field(default_factory=list)
    extracted_char_count: int = Field(default=0, ge=0)
    cleaned_char_count: int = Field(default=0, ge=0)
    chunk_count: int = Field(default=0, ge=0)
    indexing_status: IndexingStatus = "not_indexed"
    indexed_chunk_count: int = Field(default=0, ge=0)
    indexed_at: Optional[datetime] = None
    indexing_error: Optional[str] = None
    owner_id: str = "default"
    file_hash: Optional[str] = None
    extraction_quality: ExtractionQuality = "high"
    ocr_applied: bool = False
    ocr_pages: list[int] = Field(default_factory=list)


class DocumentDetail(DocumentSummary):
    """Detailed document view including extracted text preview and segment summary."""

    extracted_text_preview: str = ""
    extracted_text: str = ""
    segments: list[ExtractionResult] = Field(default_factory=list)


class StoredDocumentRecord(DocumentDetail):
    """Internal persisted record stored in data/documents/<document_id>.json."""

    stored_filename: str
    chunks: list[TextChunk] = Field(default_factory=list)


class DocumentListResponse(BaseModel):
    """Response model for listing uploaded documents."""

    total_documents: int = Field(..., ge=0)
    documents: list[DocumentSummary] = Field(default_factory=list)


class DocumentChunksResponse(BaseModel):
    """Response model for retrieving chunks belonging to a specific document."""

    document_id: str
    document_name: str
    file_type: str
    total_chunks: int = Field(..., ge=0)
    chunks: list[TextChunk] = Field(default_factory=list)


class FileUploadResult(BaseModel):
    """Per-file outcome returned for single and multi-document uploads."""

    document_name: str
    document_id: Optional[str] = None
    file_type: Optional[str] = None
    file_size_bytes: int = Field(default=0, ge=0)
    status: DocumentStatus
    extraction_status: ExtractionStatus
    error_message: Optional[str] = None
    ocr_applied: bool = False
    extracted_char_count: int = Field(default=0, ge=0)
    chunk_count: int = Field(default=0, ge=0)
    file_hash: Optional[str] = None
    duplicate_of_document_id: Optional[str] = None
    ocr_applied: bool = False
    extraction_quality: ExtractionQuality = "high"


class UploadResponse(BaseModel):
    """Batch upload summary response."""

    message: str
    total_files: int = Field(..., ge=0)
    succeeded_count: int = Field(..., ge=0)
    failed_count: int = Field(..., ge=0)
    results: list[FileUploadResult] = Field(default_factory=list)


class DeleteDocumentResponse(BaseModel):
    """Response returned after deleting a document and its stored artifacts."""

    message: str
    document_id: str
    document_name: str


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    app_name: str
    environment: str
    version: str
    supported_formats: list[str]
    max_upload_size_mb: int
    chunk_size: int
    chunk_overlap: int


# ---------------------------------------------------------------------------
# Phase 2: Embeddings, Indexing & Semantic Search Schemas
# ---------------------------------------------------------------------------


class IndexDocumentResponse(BaseModel):
    """Result of indexing or re-indexing a single document into ChromaDB."""

    document_id: str
    document_name: str
    status: Literal["indexed", "skipped", "failed"]
    indexed_chunk_count: int = Field(default=0, ge=0)
    skipped_empty_chunks: int = Field(default=0, ge=0)
    error_message: Optional[str] = None
    indexed_at: Optional[datetime] = None


class IndexAllResponse(BaseModel):
    """Summary of indexing all uploaded and processed documents."""

    message: str
    total_documents: int = Field(..., ge=0)
    indexed_documents: int = Field(..., ge=0)
    skipped_documents: int = Field(..., ge=0)
    failed_documents: int = Field(..., ge=0)
    total_indexed_chunks: int = Field(..., ge=0)
    results: list[IndexDocumentResponse] = Field(default_factory=list)


class IndexingStatusResponse(BaseModel):
    """Aggregate indexing status across the document registry and vector store."""

    total_documents: int = Field(..., ge=0)
    indexed_documents: int = Field(..., ge=0)
    not_indexed_documents: int = Field(..., ge=0)
    failed_documents: int = Field(..., ge=0)
    total_chunks_available: int = Field(..., ge=0)
    total_indexed_chunks: int = Field(..., ge=0)
    embedding_model: str
    embedding_dimension: int = Field(..., ge=1)
    vector_store_status: str
    collection_name: str


class SearchRequest(BaseModel):
    """Semantic search request payload."""

    query: str = Field(..., min_length=1, description="Natural-language search query.")
    top_k: int = Field(default=5, ge=1, le=100, description="Maximum number of chunks to retrieve.")
    document_id: Optional[str] = Field(
        default=None,
        description="Optional document ID to restrict search to a single document.",
    )
    file_type: Optional[str] = Field(
        default=None,
        description="Optional file type filter (e.g., pdf, docx, txt, csv, xlsx).",
    )
    max_cosine_distance: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description=(
            "Optional cosine distance cutoff (0.0 = identical, 2.0 = opposite). "
            "Chunks with distance > threshold are excluded."
        ),
    )


class SearchResultItem(BaseModel):
    """Single semantic search match with source citation metadata and cosine distance."""

    chunk_id: str
    document_id: str
    document_name: str
    file_type: str
    chunk_index: int = Field(..., ge=0)
    chunk_text: str
    page_number: Optional[int] = None
    sheet_name: Optional[str] = None
    ingestion_timestamp: Optional[str] = None
    cosine_distance: float = Field(
        default=1.0,
        ge=0.0,
        description="ChromaDB cosine distance (lower means closer semantic match; not a percentage).",
    )
    bm25_score: Optional[float] = Field(
        default=None,
        description="BM25 keyword relevance score (when retrieved by keyword search).",
    )
    rrf_score: Optional[float] = Field(
        default=None,
        description="Reciprocal Rank Fusion combined score.",
    )
    reranker_score: Optional[float] = Field(
        default=None,
        description="Cross-encoder logit ranking score (higher means more relevant; not a probability).",
    )


class SearchResponse(BaseModel):
    """Semantic search response containing ranked matches and search metadata."""

    query: str
    top_k: int = Field(..., ge=1)
    total_results: int = Field(..., ge=0)
    applied_max_cosine_distance: Optional[float] = None
    filtered_document_id: Optional[str] = None
    filtered_file_type: Optional[str] = None
    retrieval_mode: str = "dense"
    reranked: bool = False
    results: list[SearchResultItem] = Field(default_factory=list)
    message: Optional[str] = None


class IndexedChunkRecord(BaseModel):
    """Stored chunk and metadata retrieved directly from ChromaDB for a document."""

    chunk_id: str
    document_id: str
    document_name: str
    file_type: str
    chunk_index: int = Field(..., ge=0)
    chunk_text: str
    page_number: Optional[int] = None
    sheet_name: Optional[str] = None
    ingestion_timestamp: Optional[str] = None


class DocumentIndexedChunksResponse(BaseModel):
    """Response listing all vectors/chunks stored in ChromaDB for a specific document."""

    document_id: str
    document_name: str
    total_indexed_chunks: int = Field(..., ge=0)
    chunks: list[IndexedChunkRecord] = Field(default_factory=list)


class DeleteIndexResponse(BaseModel):
    """Response returned after deleting a document's vectors from ChromaDB."""

    message: str
    document_id: str
    deleted_chunks: int = Field(..., ge=0)


class VectorStoreStatsResponse(BaseModel):
    """ChromaDB collection and embedding model statistics."""

    status: str
    collection_name: str
    distance_metric: str
    total_stored_chunks: int = Field(..., ge=0)
    total_indexed_documents: int = Field(..., ge=0)
    embedding_model: str
    embedding_dimension: int = Field(..., ge=1)
    device: str


# ---------------------------------------------------------------------------
# Phase 3: RAG Pipeline, Groq LLM & Conversation Memory Schemas
# ---------------------------------------------------------------------------


class SourceCitation(BaseModel):
    """Structured source citation tied to an exact retrieved chunk."""

    document_id: str
    document_name: str
    chunk_id: str
    chunk_index: int = Field(..., ge=0)
    page_number: Optional[int] = None
    sheet_name: Optional[str] = None


class ChatRequest(BaseModel):
    """Request payload for asking a grounded question via RAG."""

    question: str = Field(..., min_length=1, description="User natural-language question.")
    conversation_id: Optional[str] = Field(
        default=None,
        description="Optional existing conversation ID for follow-up context.",
    )
    document_ids: Optional[list[str]] = Field(
        default=None,
        description="Optional list of document IDs to restrict retrieval.",
    )
    top_k: Optional[int] = Field(
        default=None,
        ge=1,
        le=50,
        description="Optional override for number of chunks retrieved.",
    )
    similarity_threshold: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="Optional override for maximum cosine distance threshold.",
    )


class AnswerVerification(BaseModel):
    """Automated post-generation grounding and citation check (not a truth guarantee)."""

    verified: bool
    citation_match_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    insufficient_evidence: bool = False
    note: str = ""


class ChatResponse(BaseModel):
    """Structured RAG chat response with grounded answer and source citations."""

    status: Literal["success", "no_answer"]
    conversation_id: str
    question: str
    rewritten_query: Optional[str] = None
    answer: str
    sources: list[SourceCitation] = Field(default_factory=list)
    retrieved_chunks: int = Field(default=0, ge=0)
    model: Optional[str] = None
    retrieval_mode: str = "hybrid"
    reranked: bool = False
    verification: Optional[AnswerVerification] = None
    latencies_ms: Optional[dict[str, float]] = None


class ChatMessageRecord(BaseModel):
    """Persisted message within a conversation."""

    message_id: int
    conversation_id: str
    role: Literal["user", "assistant"]
    content: str
    sources: list[SourceCitation] = Field(default_factory=list)
    status: Optional[str] = None
    model: Optional[str] = None
    created_at: datetime


class ConversationSummary(BaseModel):
    """Conversation metadata displayed in sidebar listings."""

    conversation_id: str
    title: str
    created_at: datetime
    updated_at: datetime
    message_count: int = Field(default=0, ge=0)
    last_message_preview: Optional[str] = None


class RenameConversationRequest(BaseModel):
    """Request payload for renaming a saved conversation."""

    title: str = Field(..., min_length=1, max_length=120)


class NewConversationResponse(BaseModel):
    """Response returned when creating a new conversation."""

    conversation_id: str
    title: str
    created_at: datetime


class ConversationHistoryResponse(BaseModel):
    """Full ordered message history for a single conversation."""

    conversation_id: str
    title: str
    created_at: datetime
    updated_at: datetime
    selected_document_ids: list[str] = Field(default_factory=list)
    total_messages: int = Field(default=0, ge=0)
    messages: list[ChatMessageRecord] = Field(default_factory=list)


class ConversationListResponse(BaseModel):
    """List of saved conversations sorted most-recent first."""

    total_conversations: int = Field(..., ge=0)
    conversations: list[ConversationSummary] = Field(default_factory=list)


class ConversationActionResponse(BaseModel):
    """Confirmation response for clearing or deleting a conversation."""

    message: str
    conversation_id: str


class LLMStatusResponse(BaseModel):
    """Public Groq LLM readiness status without exposing secrets."""

    configured: bool
    provider: str = "groq"
    model: str
    temperature: float
    max_tokens: int
    status: Literal["configured", "missing_api_key"]
    message: str


# ---------------------------------------------------------------------------
# Phase 4: Safe Public Settings & Runtime Tuning Schemas
# ---------------------------------------------------------------------------


class AppSettingsResponse(BaseModel):
    """Publicly readable application settings (no secrets or server paths)."""

    app_name: str
    app_env: str
    version: str
    supported_formats: list[str]
    max_upload_size_mb: int
    chunk_size: int
    chunk_overlap: int
    embedding_model_name: str
    embedding_dimension: int
    embedding_batch_size: int
    embedding_device: str
    chroma_collection_name: str
    vector_store_status: str
    groq_model: str
    groq_configured: bool
    groq_temperature: float
    groq_max_tokens: int
    rag_top_k: int
    rag_similarity_threshold: float
    max_context_chars: int
    chat_history_limit: int
    chat_max_input_chars: int
    hybrid_search_enabled: bool = True
    reranker_enabled: bool = True
    reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    ocr_enabled: bool = True
    auth_enabled: bool = True


class AppSettingsUpdateRequest(BaseModel):
    """Safe runtime-updatable RAG and LLM parameters (validated, non-secret)."""

    rag_top_k: Optional[int] = Field(default=None, ge=1, le=50)
    rag_similarity_threshold: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    max_context_chars: Optional[int] = Field(default=None, ge=500, le=50000)
    groq_temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    groq_max_tokens: Optional[int] = Field(default=None, ge=64, le=8192)
    chat_history_limit: Optional[int] = Field(default=None, ge=0, le=50)
    hybrid_search_enabled: Optional[bool] = None
    reranker_enabled: Optional[bool] = None
    ocr_enabled: Optional[bool] = None


# ---------------------------------------------------------------------------
# Phase 5: Authentication, Evaluation, Monitoring & Backup Schemas
# ---------------------------------------------------------------------------


class RegisterRequest(BaseModel):
    """User account registration request."""

    username: str = Field(..., min_length=3, max_length=40)
    password: str = Field(..., min_length=8, max_length=128)


class LoginRequest(BaseModel):
    """User login request."""

    username: str = Field(..., min_length=1, max_length=40)
    password: str = Field(..., min_length=1, max_length=128)


class UserPublic(BaseModel):
    """Public non-sensitive user profile."""

    user_id: str
    username: str
    role: str = "user"
    created_at: datetime


class AuthResponse(BaseModel):
    """Authentication response returning session metadata (and Bearer token for API clients)."""

    message: str
    user: UserPublic
    access_token: str
    token_type: str = "bearer"
    csrf_token: str


class AuthStatusResponse(BaseModel):
    """Current session authentication status."""

    auth_enabled: bool
    authenticated: bool
    user: Optional[UserPublic] = None


class EvalCase(BaseModel):
    """Single reproducible RAG evaluation test case."""

    case_id: str
    question: str
    expected_document_names: list[str] = Field(default_factory=list)
    expected_chunk_ids: list[str] = Field(default_factory=list)
    expected_page_number: Optional[int] = None
    reference_answer: str = ""
    answerable: bool = True
    conversation_followup_from: Optional[str] = None


class EvalCaseResult(BaseModel):
    """Evaluation outcomes for one evaluation question."""

    case_id: str
    question: str
    answerable: bool
    passed: bool
    retrieved_documents: list[str] = Field(default_factory=list)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    hit_at_k: float
    ndcg_at_k: float
    answer_relevance: float
    faithfulness: float
    citation_correctness: float
    context_relevance: float
    no_answer_correct: Optional[bool] = None
    retrieval_latency_ms: float
    answer_latency_ms: float
    generated_status: str
    failure_reason: Optional[str] = None


class EvaluationReport(BaseModel):
    """Aggregate machine-readable RAG evaluation report."""

    report_id: str
    generated_at: datetime
    dataset_name: str
    dataset_size: int
    top_k: int
    retrieval_mode: str
    reranked: bool
    mean_precision_at_k: float
    mean_recall_at_k: float
    mrr: float
    mean_hit_rate_at_k: float
    mean_ndcg_at_k: float
    mean_answer_relevance: float
    mean_faithfulness: float
    mean_citation_correctness: float
    mean_context_relevance: float
    no_answer_accuracy: float
    avg_retrieval_latency_ms: float
    avg_answer_latency_ms: float
    failed_cases: list[EvalCaseResult] = Field(default_factory=list)
    case_results: list[EvalCaseResult] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class BackupInfo(BaseModel):
    """Metadata describing a backup archive."""

    backup_name: str
    size_bytes: int
    created_at: datetime


class BackupListResponse(BaseModel):
    """Available backup archives."""

    total_backups: int
    backups: list[BackupInfo] = Field(default_factory=list)


class BackupActionResponse(BaseModel):
    """Confirmation of backup creation or restore."""

    message: str
    backup_name: str
    restored_files: int = 0


class MetricsSummaryResponse(BaseModel):
    """Operational telemetry summary (without secrets or private content)."""

    uptime_seconds: float
    total_requests: int
    total_uploads: int
    total_indexing_runs: int
    total_searches: int
    total_chat_requests: int
    avg_retrieval_latency_ms: float
    avg_reranking_latency_ms: float
    avg_llm_latency_ms: float
    auth_failures: int
    error_count: int
