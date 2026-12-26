from __future__ import annotations

import hashlib
import io
import json
import re
import tempfile
import zipfile
from dataclasses import replace
from functools import cached_property
from pathlib import Path
from threading import Lock
from typing import Protocol

from fastapi import HTTPException, UploadFile

from app.config.config import Settings
from app.schemas.schema import Page, ParsedDocument
from logger.logs import get_aidis_logger, LOGGER_NAME

SUPPORTED = {".pdf", ".docx", ".txt"}
LOCAL_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
PDF_PARSE_LOCK = Lock()
EMBED_BATCH_SIZE = 32

logger = get_aidis_logger(LOGGER_NAME)


# ============================================================
# EMBEDDINGS
# ============================================================

class Embeddings(Protocol):
    """Protocol for document and query vector-generation providers."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Create embedding vectors for a list of document passages."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Create an embedding vector for one search query."""
        ...


class HuggingFaceCreditsUnavailable(HTTPException):
    """Signals that hosted Hugging Face embedding credits are unavailable."""

    def __init__(self) -> None:
        """Set the 503 status and message."""
        super().__init__(
            503,
            "Hugging Face embedding credits are unavailable. "
            "Load the documents in a new session to use local embeddings.",
        )


class LocalHuggingFaceEmbeddings:
    """Run the small BGE model locally and reuse its downloaded weights."""

    @cached_property
    def model(self):
        """Load and reuse the local BGE embedding model."""
        from fastembed import TextEmbedding

        logger.info("loading_local_embedding_model", model=LOCAL_EMBEDDING_MODEL)
        try:
            return TextEmbedding(model_name=LOCAL_EMBEDDING_MODEL, threads=4)
        except (OSError, ValueError, RuntimeError) as exc:
            logger.exception("local_embedding_model_load_failed", model=LOCAL_EMBEDDING_MODEL)
            raise HTTPException(
                503,
                "The local embedding model could not be loaded. Its first download needs internet access.",
            ) from exc

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed documents."""
        return [v.tolist() for v in self.model.passage_embed(texts, batch_size=EMBED_BATCH_SIZE)]

    def embed_query(self, text: str) -> list[float]:
        """Embed a query."""
        return next(iter(self.model.query_embed(text))).tolist()


class HuggingFaceEmbeddings:
    """Request sentence embeddings from the Hugging Face Inference API."""

    def __init__(self, model_name: str, token: str) -> None:
        """Create the Hugging Face inference client."""
        from huggingface_hub import InferenceClient

        self.client = InferenceClient(
            model=model_name, provider="hf-inference", token=token, timeout=60
        )

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """Request vectors from Hugging Face and validate the returned shape."""
        from httpx import RequestError
        from huggingface_hub.errors import HfHubHTTPError, InferenceTimeoutError

        try:
            vectors = self.client.feature_extraction(texts, truncate=True)
        except HfHubHTTPError as exc:
            status = getattr(exc.response, "status_code", None)
            logger.warning(
                "embedding_provider_error",
                provider="huggingface",
                upstream_status=status,
                batch_size=len(texts),
            )
            if status in (401, 403):
                raise HTTPException(
                    503,
                    "Hugging Face rejected the embedding request. "
                    "Check the token's Inference Providers permission.",
                ) from exc
            if status == 402:
                raise HuggingFaceCreditsUnavailable() from exc
            if status == 429:
                raise HTTPException(
                    503, "Hugging Face embedding rate limit reached. Try again later."
                ) from exc
            raise HTTPException(502, "Hugging Face could not generate embeddings.") from exc
        except InferenceTimeoutError as exc:
            logger.warning("embedding_provider_timeout", provider="huggingface", batch_size=len(texts))
            raise HTTPException(504, "Hugging Face embedding request timed out.") from exc
        except RequestError as exc:
            logger.warning("embedding_provider_unreachable", provider="huggingface", batch_size=len(texts))
            raise HTTPException(502, "Could not reach Hugging Face Inference.") from exc

        if vectors.ndim == 1 and len(texts) == 1:
            vectors = vectors.reshape(1, -1)

        if vectors.ndim != 2 or vectors.shape[0] != len(texts) or vectors.shape[1] == 0:
            logger.error(
                "embedding_invalid_shape",
                provider="huggingface",
                shape=list(vectors.shape),
                expected_rows=len(texts),
            )
            raise HTTPException(502, "Hugging Face returned invalid sentence embeddings.")
        return vectors.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed documents in batches."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH_SIZE):
            vectors.extend(self._embed(texts[start:start + EMBED_BATCH_SIZE]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed a query."""
        return self._embed([text])[0]


def make_embedder(settings: Settings) -> Embeddings:
    """Build the configured embedding provider."""
    provider = settings.embedding_provider

    if provider == "huggingface":
        return HuggingFaceEmbeddings(settings.huggingface_embedding_model, settings.huggingface_token)

    if provider == "local":
        return LocalHuggingFaceEmbeddings()

    if provider == "google":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model=settings.google_embedding_model,
            google_api_key=settings.google_api_key,
        )

    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=settings.openai_embedding_model,
            api_key=settings.openai_api_key,
        )

    raise ValueError(f"Unsupported embedding provider: {provider!r}")


# ============================================================
# UPLOAD VALIDATION AND PARSING
# ============================================================

def clean_filename(filename: str | None) -> str:
    """Reject unsafe or invalid upload names."""
    if not filename:
        raise HTTPException(status_code=400, detail="Filename is required")

    if filename != Path(filename).name or "\\" in filename or filename.startswith("."):
        raise HTTPException(status_code=400, detail="Invalid filename")

    if len(filename) > 150 or not re.fullmatch(r"[\w .()\-]+", filename, re.UNICODE):
        raise HTTPException(status_code=400, detail="Invalid filename")

    return filename


def validate_file_type(name: str, content: bytes) -> str:
    """Validate the file extension and non-empty content, and return the extension."""
    extension = Path(name).suffix.lower()
    if extension not in SUPPORTED:
        raise HTTPException(status_code=415, detail="Supported extensions: .pdf, .docx, .txt")
    if not content:
        raise HTTPException(status_code=400, detail="Empty document")

    return extension


async def read_upload_bytes(upload: UploadFile, settings: Settings) -> tuple[str, bytes]:
    """Read bounded upload bytes and validate the name, size, and file type."""
    name = clean_filename(upload.filename)
    max_bytes = settings.max_upload_mb * 1024 * 1024
    raw = await upload.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise HTTPException(status_code=413, detail=f"File exceeds {settings.max_upload_mb} MB")

    validate_file_type(name, raw)
    return name, raw


def parse_bytes(filename: str, content: bytes, settings: Settings) -> ParsedDocument:
    """Extract page-aware text from validated PDF, DOCX, or UTF-8 TXT bytes."""
    name = clean_filename(filename)
    extension = validate_file_type(name, content)
    if len(content) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large")

    pages: list[Page]
    try:
        if extension == ".pdf":
            if not content.startswith(b"%PDF-"):
                raise HTTPException(422, "The file does not have a valid PDF header.")
            import fitz

            # PyMuPDF does not support concurrent use from multiple threads.
            with PDF_PARSE_LOCK, fitz.open(stream=content, filetype="pdf") as pdf:
                if pdf.is_encrypted:
                    raise HTTPException(422, "Password-protected PDFs are not supported.")
                if len(pdf) > settings.max_pages:
                    raise HTTPException(status_code=413, detail="Too many PDF pages")
                pages = []
                extracted_chars = 0
                for number, page in enumerate(pdf, start=1):
                    text = (page.get_text("text") or "").strip()
                    extracted_chars += len(text)
                    if extracted_chars > settings.max_extracted_chars:
                        raise HTTPException(
                            413, f"Extracted text exceeds {settings.max_extracted_chars:,} characters"
                        )
                    pages.append(Page(number, text))

        elif extension == ".docx":
            if not zipfile.is_zipfile(io.BytesIO(content)):
                raise HTTPException(422, "The file is not a valid DOCX archive.")
            with zipfile.ZipFile(io.BytesIO(content)) as z:
                if "word/document.xml" not in z.namelist():
                    raise HTTPException(422, "The DOCX archive is missing its document content.")
                # Prevent archive bombs before allowing extraction through docx2txt.
                if sum(m.file_size for m in z.infolist()) > settings.max_upload_mb * 1024 * 1024 * 5:
                    raise HTTPException(422, "The DOCX archive exceeds the size limit after extraction.")
            import docx2txt

            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "input.docx"
                path.write_bytes(content)
                try:
                    docx_text = docx2txt.process(str(path))
                except Exception as exc:  # docx2txt can raise KeyError, XML errors, etc.
                    raise ValueError("DOCX extraction failed") from exc
                pages = [Page(1, docx_text.strip())]

        else:
            text = content.decode("utf-8-sig")
            if "\x00" in text:
                raise HTTPException(422, "The TXT file contains binary data.")
            pages = [Page(1, text.strip())]

    except HTTPException:
        raise

    except (ValueError, RuntimeError, OSError, zipfile.BadZipFile) as exc:
        detail = f"Could not read the {extension} file. Check that it opens correctly."
        if extension == ".txt" and isinstance(exc, UnicodeError):
            detail = "The TXT file could not be decoded. Save it as UTF-8 and try again."
        logger.warning("document_parse_failed", filename=name, extension=extension, error=type(exc).__name__)
        raise HTTPException(422, detail) from exc

    if not any(page.text for page in pages):
        raise HTTPException(status_code=422, detail="No extractable text; scanned PDF needs OCR")
    if sum(len(page.text) for page in pages) > settings.max_extracted_chars:
        raise HTTPException(
            status_code=413,
            detail=f"Extracted text exceeds {settings.max_extracted_chars:,} characters",
        )
    return ParsedDocument(filename=name, content=content, pages=pages)


# ============================================================
# CHUNKING
# ============================================================

def chunk_pages(doc: ParsedDocument, chunk_size: int, overlap: int) -> list[dict]:
    """Split text into overlapping chunks while retaining page references."""
    chunks: list[dict] = []
    for page in doc.pages:
        text = page.text
        if not text:
            continue
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))

            if end < len(text):
                # Prefer to break at whitespace or a line break near the chunk end.
                lower = max(start + chunk_size // 2, end - 80)
                boundary = max(text.rfind(" ", lower, end), text.rfind("\n", lower, end))
                if boundary > start:
                    end = boundary

            piece = text[start:end].strip()
            if piece:
                chunks.append({"document": doc.filename, "page": page.number, "text": piece})

            if end >= len(text):
                break
            start = max(start + 1, end - overlap)

    return chunks


# ============================================================
# DATASET INGESTION
# ============================================================

class DocumentIngestionService:
    """Parse and validate files from the configured server dataset."""

    def __init__(self, settings: Settings) -> None:
        """Store the application settings."""
        self.settings = settings

    def dataset_files(self) -> list[Path]:
        """Find supported files in the configured dataset directory."""
        dataset_dir = self.settings.dataset_dir
        if not dataset_dir.is_dir():
            raise HTTPException(status_code=404, detail="Dataset folder is not available.")

        root = dataset_dir.resolve()
        # Skip symlinks and anything that resolves outside the dataset folder.
        files = sorted(
            path
            for path in dataset_dir.rglob("*")
            if path.suffix.lower() in SUPPORTED
            and path.is_file()
            and not path.is_symlink()
            and path.resolve().is_relative_to(root)
        )

        if not files:
            raise HTTPException(
                status_code=404,
                detail="No PDF, DOCX or TXT files found in the dataset folder",
            )

        if len(files) > self.settings.max_dataset_files:
            raise HTTPException(
                status_code=400,
                detail=f"Dataset contains more than {self.settings.max_dataset_files} supported files",
            )

        return files

    def _embedding_model_name(self) -> str:
        """Return the model name used by the configured embedding provider."""
        s = self.settings
        return {
            "huggingface": s.huggingface_embedding_model,
            "local": LOCAL_EMBEDDING_MODEL,
            "google": s.google_embedding_model,
            "openai": s.openai_embedding_model,
        }.get(s.embedding_provider, "")

    def dataset_snapshot(self) -> tuple[str, set[tuple[str, str]]]:
        """Identify the current dataset without parsing it or generating embeddings."""
        entries = []
        documents = set()
        limit = self.settings.max_dataset_file_mb * 1024 * 1024
        for path in self.dataset_files():
            relative_path = path.relative_to(self.settings.dataset_dir).as_posix()

            try:
                stat = path.stat()
                if stat.st_size > limit:
                    entries.append((relative_path, "oversized", stat.st_size, stat.st_mtime_ns))
                    continue

                with path.open("rb") as file:
                    digest = hashlib.file_digest(file, "sha256").hexdigest()  # Python 3.11+
            except OSError:
                entries.append((relative_path, "unreadable"))
                continue

            entries.append((relative_path, digest))
            documents.add((path.name, digest))

        # The embedding provider and model are part of the key, because vectors
        # from different models cannot share an index.
        profile = (
            self.settings.chunk_size,
            self.settings.chunk_overlap,
            self.settings.max_dataset_file_mb,
            self.settings.max_dataset_pages,
            self.settings.max_dataset_extracted_chars,
            self.settings.embedding_provider,
            self._embedding_model_name(),
        )

        key = hashlib.sha256(json.dumps([profile, entries]).encode()).hexdigest()
        return key, documents

    def load_dataset(self) -> tuple[list[ParsedDocument], list[dict[str, str]], int]:
        """Parse dataset files and record any skipped files."""
        dataset_dir = self.settings.dataset_dir
        files = self.dataset_files()
        logger.info("dataset_files_found", files=len(files))

        dataset_settings = replace(
            self.settings,
            max_upload_mb=self.settings.max_dataset_file_mb,
            max_pages=self.settings.max_dataset_pages,
            max_extracted_chars=self.settings.max_dataset_extracted_chars,
        )
        documents: list[ParsedDocument] = []
        skipped: list[dict[str, str]] = []
        for path in files:
            relative_name = path.relative_to(dataset_dir).as_posix()
            try:
                if path.stat().st_size > dataset_settings.max_upload_mb * 1024 * 1024:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds {dataset_settings.max_upload_mb} MB",
                    )
                documents.append(parse_bytes(path.name, path.read_bytes(), dataset_settings))
                continue
            except HTTPException as exc:
                reason = str(exc.detail)
            except OSError:
                reason = "Could not read the file from disk."
            except Exception:
                # One unexpected parser failure must not abort the whole dataset.
                logger.exception("dataset_file_failed", file=relative_name)
                reason = "Unexpected error while processing the file."

            skipped.append({"file": relative_name, "reason": reason})
            logger.warning("dataset_file_skipped", file=relative_name, reason=reason)

        if not documents:
            raise HTTPException(
                status_code=422,
                detail="Dataset files were found, but none could be processed",
            )
        return documents, skipped, len(files)