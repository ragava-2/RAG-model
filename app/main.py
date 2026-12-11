"""FastAPI entry point and REST API routes for DocuMind AI (Phases 1–5)."""

from __future__ import annotations

import hmac
import logging
import mimetypes
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Optional

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.backup import BackupError, create_backup, list_backups, restore_backup
from app.config import Settings, configure_logging, get_settings
from app.evaluation.evaluator import evaluate_rag_system
from app.ingestion.ocr import is_tesseract_available
from app.ingestion.pipeline import (
    DocumentNotFoundError,
    InvalidDocumentIdError,
    delete_document,
    get_document_chunks,
    get_document_detail,
    list_documents,
    process_uploaded_files,
)
from app.monitoring import metrics_registry
from app.rag.chat_memory import (
    ChatMemoryStore,
    ConversationNotFoundError,
    InvalidConversationIdError,
    get_chat_memory_store,
)
from app.rag.embeddings import EmbeddingError, EmbeddingService, get_embedding_service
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
from app.rag.pipeline import NoIndexedDocumentsError, answer_question, get_llm_status
from app.rag.reranker import CrossEncoderReranker, get_reranker
from app.rag.retrieval_service import (
    get_indexed_document_chunks,
    get_vector_store_stats,
    search_documents,
)
from app.rag.vector_store import ChromaVectorStore, VectorStoreError, get_vector_store
from app.schemas import (
    AppSettingsResponse,
    AppSettingsUpdateRequest,
    AuthResponse,
    AuthStatusResponse,
    BackupActionResponse,
    BackupInfo,
    BackupListResponse,
    ChatRequest,
    ChatResponse,
    ConversationActionResponse,
    ConversationHistoryResponse,
    ConversationListResponse,
    ConversationSummary,
    DeleteDocumentResponse,
    DeleteIndexResponse,
    DocumentChunksResponse,
    DocumentDetail,
    DocumentIndexedChunksResponse,
    DocumentListResponse,
    EvalCase,
    EvaluationReport,
    HealthResponse,
    IndexAllResponse,
    IndexDocumentResponse,
    IndexingStatusResponse,
    LLMStatusResponse,
    LoginRequest,
    MetricsSummaryResponse,
    NewConversationResponse,
    RegisterRequest,
    RenameConversationRequest,
    SearchRequest,
    SearchResponse,
    UploadResponse,
    UserPublic,
    VectorStoreStatsResponse,
)
from app.security.auth import (
    CSRF_HEADER_NAME,
    SESSION_COOKIE_NAME,
    AuthStore,
    InvalidCredentialsError,
    UserAlreadyExistsError,
    get_auth_store,
)
from app.security.rate_limiter import RateLimiter, RateLimitExceededError

# Ensure reliable static asset MIME types on Windows 11
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("text/css", ".css")

APP_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = APP_DIR / "templates"
STATIC_DIR = APP_DIR / "static"

logger = logging.getLogger(__name__)

_DEFAULT_LOCAL_USER = UserPublic(
    user_id="default",
    username="local",
    role="user",
    created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
)
_GLOBAL_RATE_LIMITER = RateLimiter(window_seconds=60)


def get_embedding_service_dep(
    current_settings: Annotated[Settings, Depends(get_settings)],
) -> EmbeddingService:
    """FastAPI dependency returning the cached local EmbeddingService."""
    return get_embedding_service(current_settings)


def get_vector_store_dep(
    current_settings: Annotated[Settings, Depends(get_settings)],
) -> ChromaVectorStore:
    """FastAPI dependency returning the persistent ChromaVectorStore."""
    return get_vector_store(current_settings)


def get_llm_service_dep(
    current_settings: Annotated[Settings, Depends(get_settings)],
) -> GroqLLMService:
    """FastAPI dependency returning the cached GroqLLMService."""
    return get_llm_service(current_settings)


def get_chat_memory_store_dep(
    current_settings: Annotated[Settings, Depends(get_settings)],
) -> ChatMemoryStore:
    """FastAPI dependency returning the persistent SQLite ChatMemoryStore."""
    return get_chat_memory_store(current_settings)


def get_reranker_dep(
    current_settings: Annotated[Settings, Depends(get_settings)],
) -> CrossEncoderReranker:
    """FastAPI dependency returning the cached CrossEncoderReranker."""
    return get_reranker(current_settings)


def get_auth_store_dep(
    current_settings: Annotated[Settings, Depends(get_settings)],
) -> AuthStore:
    """FastAPI dependency returning the persistent SQLite AuthStore."""
    return get_auth_store(current_settings)


def _extract_bearer_or_cookie(request: Request) -> tuple[Optional[str], bool]:
    """Return (token, came_from_cookie)."""
    auth_header = request.headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if token:
            return token, False

    cookie_token = request.cookies.get(SESSION_COOKIE_NAME)
    if cookie_token:
        return cookie_token, True
    return None, False


def get_current_user_dep(
    request: Request,
    current_settings: Annotated[Settings, Depends(get_settings)],
    auth_store: Annotated[AuthStore, Depends(get_auth_store_dep)],
) -> UserPublic:
    """
    Enforce authentication and CSRF checks on protected endpoints when AUTH_ENABLED=true.
    """
    if not current_settings.auth_enabled:
        return _DEFAULT_LOCAL_USER

    token, from_cookie = _extract_bearer_or_cookie(request)
    if not token:
        metrics_registry.inc_auth_failure()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please sign in.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        user, payload = auth_store.verify_token(token)
    except InvalidCredentialsError as exc:
        metrics_registry.inc_auth_failure()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    if from_cookie and request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        csrf_header = request.headers.get(CSRF_HEADER_NAME, "")
        expected_csrf = str(payload.get("csrf", ""))
        if not csrf_header or not expected_csrf or not hmac.compare_digest(csrf_header, expected_csrf):
            metrics_registry.inc_auth_failure()
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="CSRF validation failed.",
            )

    return user


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize logging, storage directories, vector store, chat memory, and auth store on startup."""
    settings = get_settings()
    configure_logging(settings.log_level)
    settings.ensure_directories()
    get_vector_store(settings)
    get_chat_memory_store(settings)
    get_auth_store(settings)
    logger.info(
        "Started %s (%s mode, auth=%s, hybrid=%s, reranker=%s, ocr_bin=%s)",
        settings.app_name,
        settings.app_env,
        settings.auth_enabled,
        settings.hybrid_search_enabled,
        settings.reranker_enabled,
        is_tesseract_available(settings.tesseract_cmd),
    )
    yield
    logger.info("Shutting down %s", settings.app_name)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()

    application = FastAPI(
        title=settings.app_name,
        description=(
            "DocuMind AI multi-document RAG platform supporting PDF (with local Tesseract OCR), "
            "DOCX, TXT, CSV, and XLSX ingestion, hybrid dense+BM25 search, cross-encoder reranking, "
            "Groq LLM grounded Q&A, evaluation, authentication, and backup/restore."
        ),
        version=__version__,
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-CSRF-Token"],
    )

    @application.middleware("http")
    async def security_and_monitoring_middleware(request: Request, call_next):
        metrics_registry.inc_request()
        active_settings = application.dependency_overrides.get(get_settings, get_settings)()

        # Enforce JSON request body limit for non-multipart endpoints
        path = request.url.path
        content_length = request.headers.get("content-length")
        if content_length and path != "/api/documents/upload":
            try:
                if int(content_length) > 1024 * 1024:
                    return JSONResponse(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        content={"detail": "Request payload exceeds 1 MB JSON limit."},
                    )
            except ValueError:
                pass

        # Rate limit API endpoints when enabled (skip static assets & health checks)
        if path.startswith("/api/"):
            client_ip = request.client.host if request.client else "unknown"
            is_auth_route = path in {"/api/auth/login", "/api/auth/register"}
            bucket = "auth" if is_auth_route else "api"
            limit = (
                active_settings.auth_rate_limit_per_minute
                if is_auth_route
                else active_settings.rate_limit_requests_per_minute
            )
            try:
                _GLOBAL_RATE_LIMITER.check(client_ip, bucket, limit)
            except RateLimitExceededError as exc:
                return JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content={"detail": str(exc)},
                )

        response = await call_next(request)
        if response.status_code >= 500:
            metrics_registry.inc_error()

        # Security headers
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        if not path.startswith(("/docs", "/redoc")):
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; "
                "style-src 'self' 'unsafe-inline'; "
                "script-src 'self'; "
                "img-src 'self' data:; "
                "connect-src 'self';"
            )
        return response

    if STATIC_DIR.exists():
        application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(_: Request, exc: Exception) -> JSONResponse:
        metrics_registry.inc_error()
        logger.exception("Unhandled server exception: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "An internal server error occurred."},
        )

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def dashboard() -> HTMLResponse:
        """Serve the DocuMind AI dashboard."""
        index_path = TEMPLATES_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Dashboard template not found.",
            )
        return HTMLResponse(content=index_path.read_text(encoding="utf-8"))

    @application.get(
        "/health",
        response_model=HealthResponse,
        tags=["System"],
        summary="Check application health",
    )
    async def health_check(
        current_settings: Annotated[Settings, Depends(get_settings)],
    ) -> HealthResponse:
        """Return operational status and active ingestion configuration."""
        current_settings.ensure_directories()
        return HealthResponse(
            status="healthy",
            app_name=current_settings.app_name,
            environment=current_settings.app_env,
            version=__version__,
            supported_formats=[ext.lstrip(".").upper() for ext in current_settings.allowed_extensions],
            max_upload_size_mb=current_settings.max_upload_size_mb,
            chunk_size=current_settings.chunk_size,
            chunk_overlap=current_settings.chunk_overlap,
        )

    # -----------------------------------------------------------------------
    # Phase 5: Authentication & Session Endpoints
    # -----------------------------------------------------------------------

    def _set_auth_cookies(
        response: Response,
        token: str,
        current_settings: Settings,
    ) -> None:
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=token,
            httponly=True,
            samesite="lax",
            secure=current_settings.auth_cookie_secure,
            max_age=current_settings.auth_token_ttl_minutes * 60,
            path="/",
        )

    @application.post(
        "/api/auth/register",
        response_model=AuthResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Authentication"],
        summary="Register a new user account with Argon2id password hashing",
    )
    def register_endpoint(
        payload: RegisterRequest,
        response: Response,
        current_settings: Annotated[Settings, Depends(get_settings)],
        auth_store: Annotated[AuthStore, Depends(get_auth_store_dep)],
    ) -> AuthResponse:
        try:
            user = auth_store.register_user(payload.username, payload.password)
        except UserAlreadyExistsError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        token, csrf = auth_store.issue_token(user)
        _set_auth_cookies(response, token, current_settings)
        return AuthResponse(
            message="Account created and signed in.",
            user=user,
            access_token=token,
            csrf_token=csrf,
        )

    @application.post(
        "/api/auth/login",
        response_model=AuthResponse,
        tags=["Authentication"],
        summary="Sign in with username and password",
    )
    def login_endpoint(
        payload: LoginRequest,
        response: Response,
        current_settings: Annotated[Settings, Depends(get_settings)],
        auth_store: Annotated[AuthStore, Depends(get_auth_store_dep)],
    ) -> AuthResponse:
        try:
            user = auth_store.authenticate_user(payload.username, payload.password)
        except InvalidCredentialsError as exc:
            metrics_registry.inc_auth_failure()
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc

        token, csrf = auth_store.issue_token(user)
        _set_auth_cookies(response, token, current_settings)
        return AuthResponse(
            message="Signed in successfully.",
            user=user,
            access_token=token,
            csrf_token=csrf,
        )

    @application.post(
        "/api/auth/logout",
        tags=["Authentication"],
        summary="Revoke active session token and clear authentication cookies",
    )
    def logout_endpoint(
        request: Request,
        response: Response,
        auth_store: Annotated[AuthStore, Depends(get_auth_store_dep)],
    ) -> dict[str, str]:
        token, _ = _extract_bearer_or_cookie(request)
        if token:
            auth_store.revoke_token(token)
        response.delete_cookie(SESSION_COOKIE_NAME, path="/")
        return {"message": "Signed out successfully."}

    @application.get(
        "/api/auth/me",
        response_model=AuthStatusResponse,
        tags=["Authentication"],
        summary="Check current authentication state",
    )
    def auth_me_endpoint(
        request: Request,
        current_settings: Annotated[Settings, Depends(get_settings)],
        auth_store: Annotated[AuthStore, Depends(get_auth_store_dep)],
    ) -> AuthStatusResponse:
        if not current_settings.auth_enabled:
            return AuthStatusResponse(
                auth_enabled=False,
                authenticated=True,
                user=_DEFAULT_LOCAL_USER,
            )

        token, _ = _extract_bearer_or_cookie(request)
        if not token:
            return AuthStatusResponse(auth_enabled=True, authenticated=False, user=None)
        try:
            user, _ = auth_store.verify_token(token)
            return AuthStatusResponse(auth_enabled=True, authenticated=True, user=user)
        except InvalidCredentialsError:
            return AuthStatusResponse(auth_enabled=True, authenticated=False, user=None)

    # -----------------------------------------------------------------------
    # Phase 1: Document Ingestion & Management (Ownership-Protected)
    # -----------------------------------------------------------------------

    @application.post(
        "/api/documents/upload",
        response_model=UploadResponse,
        tags=["Documents"],
        summary="Upload one or multiple documents (requires authentication when AUTH_ENABLED=true)",
        responses={
            200: {"description": "Batch processed with partial failures or duplicate skips."},
            201: {"description": "All documents processed successfully."},
            400: {"description": "All uploaded files failed validation or extraction."},
            401: {"description": "Authentication required."},
            413: {"description": "Uploaded file exceeds maximum allowed size."},
        },
    )
    async def upload_documents(
        files: Annotated[list[UploadFile], File(..., description="One or more documents (PDF, DOCX, TXT, CSV, XLSX).")],
        current_settings: Annotated[Settings, Depends(get_settings)],
        current_user: Annotated[UserPublic, Depends(get_current_user_dep)],
        replace_existing: Annotated[bool, Query(description="Replace existing document if duplicate content hash is found.")] = False,
    ) -> JSONResponse:
        """
        Accept one or multiple files, validate each independently, compute SHA-256 hash
        for duplicate detection, extract and clean text (with local OCR for scanned PDFs),
        split into chunks, and persist under the authenticated user's ownership.
        """
        if not files:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No files were provided for upload.",
            )

        metrics_registry.inc_upload()
        upload_response, http_status = await process_uploaded_files(
            files,
            current_settings,
            owner_id=current_user.user_id,
            replace_existing=replace_existing,
        )
        return JSONResponse(
            status_code=http_status,
            content=upload_response.model_dump(mode="json"),
        )

    @application.get(
        "/api/documents",
        response_model=DocumentListResponse,
        tags=["Documents"],
        summary="List uploaded documents owned by the current user",
    )
    def get_documents(
        current_settings: Annotated[Settings, Depends(get_settings)],
        current_user: Annotated[UserPublic, Depends(get_current_user_dep)],
    ) -> DocumentListResponse:
        """Return metadata and chunk counts for stored documents belonging to the caller."""
        return list_documents(current_settings, owner_id=current_user.user_id)

    @application.get(
        "/api/documents/{document_id}",
        response_model=DocumentDetail,
        tags=["Documents"],
        summary="Get document details and processing summary",
        responses={
            400: {"description": "Invalid document ID."},
            401: {"description": "Authentication required."},
            404: {"description": "Document not found."},
        },
    )
    def get_document(
        document_id: str,
        current_settings: Annotated[Settings, Depends(get_settings)],
        current_user: Annotated[UserPublic, Depends(get_current_user_dep)],
    ) -> DocumentDetail:
        """Retrieve detailed metadata, extracted text preview, and extraction segments."""
        try:
            return get_document_detail(document_id, current_settings, owner_id=current_user.user_id)
        except InvalidDocumentIdError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except DocumentNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    @application.get(
        "/api/documents/{document_id}/chunks",
        response_model=DocumentChunksResponse,
        tags=["Documents"],
        summary="Inspect extracted chunks for a document",
        responses={
            400: {"description": "Invalid document ID."},
            401: {"description": "Authentication required."},
            404: {"description": "Document not found."},
        },
    )
    def read_document_chunks(
        document_id: str,
        current_settings: Annotated[Settings, Depends(get_settings)],
        current_user: Annotated[UserPublic, Depends(get_current_user_dep)],
    ) -> DocumentChunksResponse:
        """Return all generated text chunks and metadata for debugging and verification."""
        try:
            return get_document_chunks(document_id, current_settings, owner_id=current_user.user_id)
        except InvalidDocumentIdError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except DocumentNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    @application.delete(
        "/api/documents/{document_id}",
        response_model=DeleteDocumentResponse,
        tags=["Documents"],
        summary="Delete a document and its stored data",
        responses={
            400: {"description": "Invalid document ID."},
            401: {"description": "Authentication required."},
            404: {"description": "Document not found."},
        },
    )
    def remove_document(
        document_id: str,
        current_settings: Annotated[Settings, Depends(get_settings)],
        vector_store: Annotated[ChromaVectorStore, Depends(get_vector_store_dep)],
        current_user: Annotated[UserPublic, Depends(get_current_user_dep)],
    ) -> DeleteDocumentResponse:
        """Delete the original uploaded file, processed chunks, and any indexed vectors."""
        try:
            response = delete_document(document_id, current_settings, owner_id=current_user.user_id)
            vector_store.delete_document(document_id, owner_id=current_user.user_id)
            return response
        except InvalidDocumentIdError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except DocumentNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    # -----------------------------------------------------------------------
    # Phase 2 & 5: Indexing, Vector Store & Hybrid/Reranked Search Endpoints
    # -----------------------------------------------------------------------

    @application.post(
        "/api/indexing/all",
        response_model=IndexAllResponse,
        tags=["Indexing"],
        summary="Index all uploaded and processed documents owned by the caller",
    )
    def index_all_endpoint(
        current_settings: Annotated[Settings, Depends(get_settings)],
        embedding_service: Annotated[EmbeddingService, Depends(get_embedding_service_dep)],
        vector_store: Annotated[ChromaVectorStore, Depends(get_vector_store_dep)],
        current_user: Annotated[UserPublic, Depends(get_current_user_dep)],
    ) -> IndexAllResponse:
        """Generate embeddings and index all eligible documents into ChromaDB."""
        try:
            metrics_registry.inc_indexing()
            return index_all_documents(
                current_settings,
                embedding_service=embedding_service,
                vector_store=vector_store,
                owner_id=current_user.user_id,
            )
        except (EmbeddingError, VectorStoreError) as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            ) from exc

    @application.get(
        "/api/indexing/status",
        response_model=IndexingStatusResponse,
        tags=["Indexing"],
        summary="Get aggregate indexing statistics",
    )
    def indexing_status_endpoint(
        current_settings: Annotated[Settings, Depends(get_settings)],
        vector_store: Annotated[ChromaVectorStore, Depends(get_vector_store_dep)],
        current_user: Annotated[UserPublic, Depends(get_current_user_dep)],
    ) -> IndexingStatusResponse:
        """Return document indexing counts and ChromaDB knowledge base status."""
        try:
            return get_indexing_status(
                current_settings,
                vector_store=vector_store,
                owner_id=current_user.user_id,
            )
        except VectorStoreError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            ) from exc

    @application.post(
        "/api/indexing/{document_id}",
        response_model=IndexDocumentResponse,
        tags=["Indexing"],
        summary="Index or re-index a single document",
        responses={
            400: {"description": "Invalid document ID or document cannot be indexed."},
            401: {"description": "Authentication required."},
            404: {"description": "Document not found."},
        },
    )
    def index_single_document_endpoint(
        document_id: str,
        current_settings: Annotated[Settings, Depends(get_settings)],
        embedding_service: Annotated[EmbeddingService, Depends(get_embedding_service_dep)],
        vector_store: Annotated[ChromaVectorStore, Depends(get_vector_store_dep)],
        current_user: Annotated[UserPublic, Depends(get_current_user_dep)],
    ) -> IndexDocumentResponse:
        """Embed and store chunks for one document, replacing any prior vectors."""
        try:
            metrics_registry.inc_indexing()
            result = index_document(
                document_id,
                current_settings,
                embedding_service=embedding_service,
                vector_store=vector_store,
                owner_id=current_user.user_id,
            )
            if result.status == "failed":
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=result.error_message or "Document indexing failed.",
                )
            return result
        except InvalidDocumentIdError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except DocumentNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    @application.delete(
        "/api/indexing/{document_id}",
        response_model=DeleteIndexResponse,
        tags=["Indexing"],
        summary="Remove a document's vectors from ChromaDB",
        responses={
            400: {"description": "Invalid document ID."},
            401: {"description": "Authentication required."},
            404: {"description": "Document not found."},
        },
    )
    def delete_document_index_endpoint(
        document_id: str,
        current_settings: Annotated[Settings, Depends(get_settings)],
        vector_store: Annotated[ChromaVectorStore, Depends(get_vector_store_dep)],
        current_user: Annotated[UserPublic, Depends(get_current_user_dep)],
    ) -> DeleteIndexResponse:
        """Delete only the specified document's vectors from ChromaDB."""
        try:
            return delete_document_index(
                document_id,
                current_settings,
                vector_store=vector_store,
                owner_id=current_user.user_id,
            )
        except InvalidDocumentIdError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except DocumentNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except VectorStoreError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            ) from exc

    @application.post(
        "/api/search",
        response_model=SearchResponse,
        tags=["Semantic Search"],
        summary="Search indexed documents using hybrid dense+BM25 retrieval and optional reranking",
        responses={
            400: {"description": "Invalid query, document ID, or search parameters."},
            401: {"description": "Authentication required."},
        },
    )
    def semantic_search_endpoint(
        payload: SearchRequest,
        current_settings: Annotated[Settings, Depends(get_settings)],
        embedding_service: Annotated[EmbeddingService, Depends(get_embedding_service_dep)],
        vector_store: Annotated[ChromaVectorStore, Depends(get_vector_store_dep)],
        reranker: Annotated[CrossEncoderReranker, Depends(get_reranker_dep)],
        current_user: Annotated[UserPublic, Depends(get_current_user_dep)],
    ) -> SearchResponse:
        """Execute hybrid search across the user's indexed documents."""
        try:
            return search_documents(
                query=payload.query,
                settings=current_settings,
                top_k=payload.top_k,
                document_id=payload.document_id,
                file_type=payload.file_type,
                max_cosine_distance=payload.max_cosine_distance,
                owner_id=current_user.user_id,
                embedding_service=embedding_service,
                vector_store=vector_store,
                reranker=reranker,
            )
        except (InvalidDocumentIdError, ValueError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except (EmbeddingError, VectorStoreError) as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            ) from exc

    @application.get(
        "/api/search/document/{document_id}",
        response_model=DocumentIndexedChunksResponse,
        tags=["Semantic Search"],
        summary="Retrieve indexed chunks stored in ChromaDB for one document",
        responses={
            400: {"description": "Invalid document ID."},
            401: {"description": "Authentication required."},
            404: {"description": "Document not found."},
        },
    )
    def get_document_indexed_chunks_endpoint(
        document_id: str,
        current_settings: Annotated[Settings, Depends(get_settings)],
        vector_store: Annotated[ChromaVectorStore, Depends(get_vector_store_dep)],
        current_user: Annotated[UserPublic, Depends(get_current_user_dep)],
    ) -> DocumentIndexedChunksResponse:
        """Return all chunks and metadata currently stored in ChromaDB for a document."""
        try:
            return get_indexed_document_chunks(
                document_id,
                current_settings,
                vector_store=vector_store,
                owner_id=current_user.user_id,
            )
        except InvalidDocumentIdError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except DocumentNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except VectorStoreError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            ) from exc

    @application.get(
        "/api/vector-store/stats",
        response_model=VectorStoreStatsResponse,
        tags=["Vector Store"],
        summary="Get ChromaDB collection statistics",
    )
    def vector_store_stats_endpoint(
        current_settings: Annotated[Settings, Depends(get_settings)],
        vector_store: Annotated[ChromaVectorStore, Depends(get_vector_store_dep)],
        current_user: Annotated[UserPublic, Depends(get_current_user_dep)],
    ) -> VectorStoreStatsResponse:
        """Return ChromaDB collection metrics, embedding model details, and device info."""
        try:
            return get_vector_store_stats(
                current_settings,
                vector_store=vector_store,
                owner_id=current_user.user_id,
            )
        except VectorStoreError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            ) from exc

    # -----------------------------------------------------------------------
    # Phase 3 & 5: RAG Chat, Conversation Memory & Groq LLM Endpoints
    # -----------------------------------------------------------------------

    @application.get(
        "/api/llm/status",
        response_model=LLMStatusResponse,
        tags=["RAG Chat"],
        summary="Check Groq LLM configuration readiness without exposing secrets",
    )
    def llm_status_endpoint(
        current_settings: Annotated[Settings, Depends(get_settings)],
        llm_service: Annotated[GroqLLMService, Depends(get_llm_service_dep)],
    ) -> LLMStatusResponse:
        """Report whether the Groq API key and model configuration are ready."""
        return get_llm_status(current_settings, llm_service=llm_service)

    @application.post(
        "/api/chat/new",
        response_model=NewConversationResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["RAG Chat"],
        summary="Create a new isolated conversation",
    )
    def create_conversation_endpoint(
        memory_store: Annotated[ChatMemoryStore, Depends(get_chat_memory_store_dep)],
        current_user: Annotated[UserPublic, Depends(get_current_user_dep)],
    ) -> NewConversationResponse:
        """Initialize a new persistent conversation session."""
        return memory_store.create_conversation(owner_id=current_user.user_id)

    @application.get(
        "/api/chat/conversations",
        response_model=ConversationListResponse,
        tags=["RAG Chat"],
        summary="List saved conversations owned by the current user",
    )
    def list_conversations_endpoint(
        memory_store: Annotated[ChatMemoryStore, Depends(get_chat_memory_store_dep)],
        current_user: Annotated[UserPublic, Depends(get_current_user_dep)],
    ) -> ConversationListResponse:
        """Return all persisted conversations belonging to the caller sorted by latest activity."""
        return memory_store.list_conversations(owner_id=current_user.user_id)

    @application.get(
        "/api/chat/history/{conversation_id}",
        response_model=ConversationHistoryResponse,
        tags=["RAG Chat"],
        summary="Retrieve conversation message history",
        responses={
            400: {"description": "Invalid conversation ID."},
            401: {"description": "Authentication required."},
            404: {"description": "Conversation not found."},
        },
    )
    def get_conversation_history_endpoint(
        conversation_id: str,
        memory_store: Annotated[ChatMemoryStore, Depends(get_chat_memory_store_dep)],
        current_user: Annotated[UserPublic, Depends(get_current_user_dep)],
    ) -> ConversationHistoryResponse:
        """Return all messages and source citations for a conversation owned by the caller."""
        try:
            return memory_store.get_conversation_history(
                conversation_id,
                owner_id=current_user.user_id,
            )
        except InvalidConversationIdError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except ConversationNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    @application.post(
        "/api/chat/clear/{conversation_id}",
        response_model=ConversationActionResponse,
        tags=["RAG Chat"],
        summary="Clear messages in a conversation while keeping the conversation",
        responses={
            400: {"description": "Invalid conversation ID."},
            401: {"description": "Authentication required."},
            404: {"description": "Conversation not found."},
        },
    )
    def clear_conversation_endpoint(
        conversation_id: str,
        memory_store: Annotated[ChatMemoryStore, Depends(get_chat_memory_store_dep)],
        current_user: Annotated[UserPublic, Depends(get_current_user_dep)],
    ) -> ConversationActionResponse:
        """Remove all messages from an owned conversation without deleting the conversation ID."""
        try:
            return memory_store.clear_conversation(conversation_id, owner_id=current_user.user_id)
        except InvalidConversationIdError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except ConversationNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    @application.patch(
        "/api/chat/conversations/{conversation_id}",
        response_model=ConversationSummary,
        tags=["RAG Chat"],
        summary="Rename a saved conversation",
        responses={
            400: {"description": "Invalid conversation ID or title."},
            401: {"description": "Authentication required."},
            404: {"description": "Conversation not found."},
        },
    )
    def rename_conversation_endpoint(
        conversation_id: str,
        payload: RenameConversationRequest,
        memory_store: Annotated[ChatMemoryStore, Depends(get_chat_memory_store_dep)],
        current_user: Annotated[UserPublic, Depends(get_current_user_dep)],
    ) -> ConversationSummary:
        """Update the title of an existing owned conversation."""
        try:
            return memory_store.rename_conversation(
                conversation_id,
                payload.title,
                owner_id=current_user.user_id,
            )
        except (InvalidConversationIdError, ValueError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except ConversationNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    @application.delete(
        "/api/chat/conversations/{conversation_id}",
        response_model=ConversationActionResponse,
        tags=["RAG Chat"],
        summary="Delete a conversation and its history",
        responses={
            400: {"description": "Invalid conversation ID."},
            401: {"description": "Authentication required."},
            404: {"description": "Conversation not found."},
        },
    )
    def delete_conversation_endpoint(
        conversation_id: str,
        memory_store: Annotated[ChatMemoryStore, Depends(get_chat_memory_store_dep)],
        current_user: Annotated[UserPublic, Depends(get_current_user_dep)],
    ) -> ConversationActionResponse:
        """Delete an owned conversation and all persisted messages."""
        try:
            return memory_store.delete_conversation(conversation_id, owner_id=current_user.user_id)
        except InvalidConversationIdError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except ConversationNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    @application.post(
        "/api/chat",
        response_model=ChatResponse,
        tags=["RAG Chat"],
        summary="Ask a question grounded in indexed documents via Advanced RAG + Groq",
        responses={
            400: {"description": "Invalid question, document ID, or no indexed documents."},
            401: {"description": "Authentication required."},
            404: {"description": "Specified conversation or document ID not found."},
            429: {"description": "Groq API rate limit exceeded."},
            502: {"description": "Groq LLM service error or unavailable model."},
            503: {"description": "Groq API key not configured."},
            504: {"description": "Groq API request timed out."},
        },
    )
    def chat_endpoint(
        payload: ChatRequest,
        current_settings: Annotated[Settings, Depends(get_settings)],
        embedding_service: Annotated[EmbeddingService, Depends(get_embedding_service_dep)],
        vector_store: Annotated[ChromaVectorStore, Depends(get_vector_store_dep)],
        llm_service: Annotated[GroqLLMService, Depends(get_llm_service_dep)],
        memory_store: Annotated[ChatMemoryStore, Depends(get_chat_memory_store_dep)],
        reranker: Annotated[CrossEncoderReranker, Depends(get_reranker_dep)],
        current_user: Annotated[UserPublic, Depends(get_current_user_dep)],
    ) -> ChatResponse:
        """Execute end-to-end Phase 5 RAG retrieval, reranking, Groq generation, and verification."""
        try:
            return answer_question(
                question=payload.question,
                settings=current_settings,
                conversation_id=payload.conversation_id,
                document_ids=payload.document_ids,
                top_k=payload.top_k,
                similarity_threshold=payload.similarity_threshold,
                owner_id=current_user.user_id,
                embedding_service=embedding_service,
                vector_store=vector_store,
                llm_service=llm_service,
                memory_store=memory_store,
                reranker=reranker,
            )
        except (InvalidDocumentIdError, InvalidConversationIdError, NoIndexedDocumentsError, ValueError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except (ConversationNotFoundError, DocumentNotFoundError) as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except MissingAPIKeyError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
        except LLMRateLimitError as exc:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)) from exc
        except LLMTimeoutError as exc:
            raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=str(exc)) from exc
        except (
            LLMAuthenticationError,
            LLMModelUnavailableError,
            LLMConnectionError,
            LLMError,
            EmbeddingError,
            VectorStoreError,
        ) as exc:
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    # -----------------------------------------------------------------------
    # Phase 5: Evaluation, Monitoring, Settings & Backup Endpoints
    # -----------------------------------------------------------------------

    @application.post(
        "/api/evaluation/run",
        response_model=EvaluationReport,
        tags=["Evaluation"],
        summary="Run reproducible RAG evaluation across retrieval and answer quality metrics",
    )
    def run_evaluation_endpoint(
        current_settings: Annotated[Settings, Depends(get_settings)],
        embedding_service: Annotated[EmbeddingService, Depends(get_embedding_service_dep)],
        vector_store: Annotated[ChromaVectorStore, Depends(get_vector_store_dep)],
        llm_service: Annotated[GroqLLMService, Depends(get_llm_service_dep)],
        memory_store: Annotated[ChatMemoryStore, Depends(get_chat_memory_store_dep)],
        reranker: Annotated[CrossEncoderReranker, Depends(get_reranker_dep)],
        current_user: Annotated[UserPublic, Depends(get_current_user_dep)],
        cases: Optional[list[EvalCase]] = None,
    ) -> EvaluationReport:
        """Evaluate retrieval (Precision@K, Recall@K, MRR, HitRate@K, nDCG@K) and answer quality."""
        return evaluate_rag_system(
            settings=current_settings,
            cases=cases,
            top_k=current_settings.rag_top_k,
            owner_id=current_user.user_id,
            embedding_service=embedding_service,
            vector_store=vector_store,
            llm_service=llm_service,
            memory_store=memory_store,
            reranker=reranker,
        )

    @application.get(
        "/api/metrics",
        response_model=MetricsSummaryResponse,
        tags=["Monitoring"],
        summary="Get operational request and latency metrics",
    )
    def metrics_endpoint(
        _: Annotated[UserPublic, Depends(get_current_user_dep)],
    ) -> MetricsSummaryResponse:
        """Return operational telemetry counters and rolling average latencies."""
        return metrics_registry.snapshot()

    @application.post(
        "/api/backup/create",
        response_model=BackupInfo,
        tags=["Backup & Restore"],
        summary="Create a ZIP backup of persistent storage",
    )
    def create_backup_endpoint(
        current_settings: Annotated[Settings, Depends(get_settings)],
        _: Annotated[UserPublic, Depends(get_current_user_dep)],
    ) -> BackupInfo:
        try:
            return create_backup(current_settings)
        except BackupError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @application.get(
        "/api/backup/list",
        response_model=BackupListResponse,
        tags=["Backup & Restore"],
        summary="List available backup archives",
    )
    def list_backups_endpoint(
        current_settings: Annotated[Settings, Depends(get_settings)],
        _: Annotated[UserPublic, Depends(get_current_user_dep)],
    ) -> BackupListResponse:
        return list_backups(current_settings)

    @application.post(
        "/api/backup/restore/{backup_name}",
        response_model=BackupActionResponse,
        tags=["Backup & Restore"],
        summary="Restore persistent storage from a backup archive",
    )
    def restore_backup_endpoint(
        backup_name: str,
        current_settings: Annotated[Settings, Depends(get_settings)],
        _: Annotated[UserPublic, Depends(get_current_user_dep)],
    ) -> BackupActionResponse:
        try:
            return restore_backup(backup_name, current_settings)
        except BackupError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @application.get(
        "/api/settings",
        response_model=AppSettingsResponse,
        tags=["System"],
        summary="Read safe non-secret application settings",
    )
    def get_public_settings_endpoint(
        current_settings: Annotated[Settings, Depends(get_settings)],
        vector_store: Annotated[ChromaVectorStore, Depends(get_vector_store_dep)],
        llm_service: Annotated[GroqLLMService, Depends(get_llm_service_dep)],
    ) -> AppSettingsResponse:
        """Return safe configuration metadata for the Settings view without exposing secrets."""
        from app.rag.embeddings import resolve_embedding_device

        stats = vector_store.get_stats()
        device = resolve_embedding_device(
            current_settings.embedding_device,
            enable_cuda=current_settings.enable_cuda,
        )
        return AppSettingsResponse(
            app_name=current_settings.app_name,
            app_env=current_settings.app_env,
            version=__version__,
            supported_formats=[ext.lstrip(".").upper() for ext in current_settings.allowed_extensions],
            max_upload_size_mb=current_settings.max_upload_size_mb,
            chunk_size=current_settings.chunk_size,
            chunk_overlap=current_settings.chunk_overlap,
            embedding_model_name=current_settings.embedding_model_name,
            embedding_dimension=current_settings.embedding_dimension,
            embedding_batch_size=current_settings.embedding_batch_size,
            embedding_device=device,
            chroma_collection_name=current_settings.chroma_collection_name,
            vector_store_status=stats["status"],
            groq_model=current_settings.groq_model,
            groq_configured=llm_service.is_configured,
            groq_temperature=current_settings.groq_temperature,
            groq_max_tokens=current_settings.groq_max_tokens,
            rag_top_k=current_settings.rag_top_k,
            rag_similarity_threshold=current_settings.rag_similarity_threshold,
            max_context_chars=current_settings.max_context_chars,
            chat_history_limit=current_settings.chat_history_limit,
            chat_max_input_chars=current_settings.chat_max_input_chars,
            hybrid_search_enabled=current_settings.hybrid_search_enabled,
            reranker_enabled=current_settings.reranker_enabled,
            reranker_model_name=current_settings.reranker_model_name,
            ocr_enabled=current_settings.ocr_enabled,
            auth_enabled=current_settings.auth_enabled,
        )

    @application.patch(
        "/api/settings",
        response_model=AppSettingsResponse,
        tags=["System"],
        summary="Update safe runtime RAG and LLM tuning parameters",
    )
    def update_runtime_settings_endpoint(
        payload: AppSettingsUpdateRequest,
        current_settings: Annotated[Settings, Depends(get_settings)],
        vector_store: Annotated[ChromaVectorStore, Depends(get_vector_store_dep)],
        llm_service: Annotated[GroqLLMService, Depends(get_llm_service_dep)],
        _: Annotated[UserPublic, Depends(get_current_user_dep)],
    ) -> AppSettingsResponse:
        """Validate and update safe runtime RAG/LLM tuning parameters in memory."""
        updates = payload.model_dump(exclude_none=True)
        for field_name, field_value in updates.items():
            setattr(current_settings, field_name, field_value)

        return get_public_settings_endpoint(
            current_settings=current_settings,
            vector_store=vector_store,
            llm_service=llm_service,
        )

    return application


app = create_app()
