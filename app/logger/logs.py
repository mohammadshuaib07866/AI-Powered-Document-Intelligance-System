
from __future__ import annotations

import logging
import os
import re
import threading

from datetime import datetime
from pathlib import Path

import structlog
from structlog.stdlib import BoundLogger
from structlog.tracebacks import ExceptionDictTransformer



# Project root/logs
LOG_DIR = Path(__file__).resolve().parents[2] / "logs"

# Logger name
LOGGER_NAME = "AIDIS"

# Number of log files to retain
LOG_RETENTION = 10

# Expected log filename format:
# aidis_YYYYMMDD_HHMMSS_microseconds.jsonl
AIDIS_LOG_FILENAME = re.compile(
    r"aidis_\d{8}_\d{6}_\d{6}\.jsonl"
)


class DocumentIntelligenceLogger:
    """
    Write structured JSON logs to files and console.

    Features:
        - Structured JSON logging
        - File and console handlers
        - Thread-safe handler management
        - Automatic log retention
        - Handler cleanup
    """

    # Class-level locks
    _configuration_lock = threading.Lock()
    _handler_lock = threading.Lock()
    _retention_lock = threading.Lock()

    # Configure structlog only once per process
    _structlog_configured = False

    def __init__(
        self,
        log_dir: str | Path = LOG_DIR,
        level: int = logging.INFO,
        console: bool = True,
    ) -> None:

        # Resolve and create log directory
        self.logs_dir = Path(log_dir).expanduser().resolve()

        self.logs_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        # Generate unique log filename
        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        self.log_file_path = (
            self.logs_dir / f"aidis_{timestamp}.jsonl"
        )

        self.level = level
        self.console = console

        # Track handlers created by this instance
        self._managed_handlers: list[
            tuple[logging.Logger, logging.Handler]
        ] = []

    

    @classmethod
    def _configure_structlog(cls) -> None:
        """Configure structlog once per process."""

        with cls._configuration_lock:

            if cls._structlog_configured:
                return

            structlog.configure(

                # Processors
                processors=[

                    # Filter messages by logging level
                    structlog.stdlib.filter_by_level,

                    # Merge contextual information
                    structlog.contextvars.merge_contextvars,

                    # Add logger name
                    structlog.stdlib.add_logger_name,

                    # Add UTC timestamp
                    structlog.processors.TimeStamper(
                        fmt="iso",
                        utc=True,
                        key="timestamp"
                    ),

                    # Render stack information
                    structlog.processors.StackInfoRenderer(),

                    # Convert exceptions into dictionaries
                    structlog.stdlib.add_log_level,
                    structlog.processors.ExceptionRenderer(
                        ExceptionDictTransformer(show_locals=False)
                    ),
                    
                    # Convert event into JSON
                    structlog.processors.JSONRenderer(),
                ],

                # Standard Python logger factory
                logger_factory=structlog.stdlib.LoggerFactory(),

                # Structured logger interface
                wrapper_class=structlog.stdlib.BoundLogger,

                # Cache logger after first use
                cache_logger_on_first_use=True
            )

            cls._structlog_configured = True

    

    def get_logger(
        self,
        name: str = LOGGER_NAME
    ) -> BoundLogger:

        """
        Return a structured logger without duplicate handlers.
        """

        # Step 1: Configure structlog
        self._configure_structlog()

        # Step 2: Normalize logger name
        logger_name = name or LOGGER_NAME

        # Step 3: Get standard Python logger
        stdlib_logger = logging.getLogger(logger_name)

        # Step 4: Set logging level
        stdlib_logger.setLevel(self.level)

        # Prevent propagation to root logger
        stdlib_logger.propagate = False

        # Step 5: Create formatter
        formatter = logging.Formatter("%(message)s")

        file_path = str(self.log_file_path)

        

        with self._handler_lock:

            # ------------------------------------------------
            # 1. Remove outdated file handlers
            # ------------------------------------------------

            for handler in list(stdlib_logger.handlers):

                old_path = getattr(
                    handler,
                    "_aidis_file_path",
                    None
                )

                if (
                    old_path is not None
                    and old_path != file_path
                ):

                    stdlib_logger.removeHandler(handler)

                    handler.flush()
                    handler.close()

            # ------------------------------------------------
            # 2. Check existing file handler
            # ------------------------------------------------

            has_file_handler = any(

                getattr(
                    handler,
                    "_aidis_file_path",
                    None
                ) == file_path

                for handler in stdlib_logger.handlers
            )

           

            if not has_file_handler:

                file_handler = logging.FileHandler(
                    self.log_file_path,
                    encoding="utf-8"
                )

                file_handler.setLevel(self.level)

                file_handler.setFormatter(formatter)

                # Mark our custom file handler
                file_handler._aidis_file_path = file_path

                # Attach handler
                stdlib_logger.addHandler(file_handler)

                # Track handler for cleanup
                self._managed_handlers.append(
                    (stdlib_logger, file_handler)
                )

                # Remove old log files
                self.prune_logs(
                    self.logs_dir,
                    active_path=self.log_file_path
                )

            

            has_console_handler = any(

                getattr(
                    handler,
                    "_aidis_console",
                    False
                )

                for handler in stdlib_logger.handlers
            )

           

            if (
                self.console
                and not has_console_handler
            ):

                console_handler = logging.StreamHandler()

                console_handler.setLevel(self.level)

                console_handler.setFormatter(formatter)

                # Mark our custom console handler
                console_handler._aidis_console = True

                # Attach handler
                stdlib_logger.addHandler(console_handler)

                # Track handler for cleanup
                self._managed_handlers.append(
                    (stdlib_logger, console_handler)
                )

        

        return structlog.get_logger(logger_name)

    

    @classmethod
    def prune_logs(
        cls,
        log_dir: Path,
        *,
        active_path: Path | None = None
    ) -> int:

        """
        Keep the newest AIDIS log files.

        Never delete the active log file.
        """

        removed = 0

        with cls._retention_lock:

            candidates = []

            active = (
                active_path.resolve()
                if active_path is not None
                else None
            )

            # Collect valid log files
            for path in log_dir.iterdir():

                if (
                    not AIDIS_LOG_FILENAME.fullmatch(path.name)
                    or path.is_symlink()
                ):
                    continue

                try:

                    if path.is_file():

                        candidates.append((
                            path.stat().st_mtime_ns,
                            path.name,
                            path
                        ))

                except OSError:
                    continue

            # Check whether active file exists
            active_exists = any(

                path.resolve() == active

                for _, _, path in candidates

            ) if active is not None else False

            # Exclude active file from deletion candidates
            inactive_logs = [

                item

                for item in candidates

                if active is None or item[2].resolve() != active
            ]

            # Reserve one slot for active log
            keep_count = (
                max(0, LOG_RETENTION - 1)
                if active_exists
                else LOG_RETENTION
            )

            # Sort newest files first
            inactive_logs.sort(reverse=True)

            # Delete files beyond retention limit
            for _, _, path in inactive_logs[keep_count:]:

                try:

                    path.unlink()

                    removed += 1

                except FileNotFoundError:
                    continue

                except OSError:

                    logging.getLogger(__name__).warning(
                        "Could not remove old AIDIS log: %s",
                        path.name
                    )

        return removed

   

    def close(self) -> None:

        """
        Flush, detach and close handlers created by this instance.
        """

        with self._handler_lock:

            while self._managed_handlers:

                logger, handler = self._managed_handlers.pop()

                # Detach handler if still attached
                if handler in logger.handlers:
                    logger.removeHandler(handler)

                try:
                    handler.flush()

                finally:
                    handler.close()

    # ========================================================
    # CONTEXT MANAGER
    # ========================================================

    def __enter__(self) -> DocumentIntelligenceLogger:

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback
    ) -> None:

        self.close()



_aidis_logger: DocumentIntelligenceLogger | None = None

_singleton_lock = threading.Lock()


def get_aidis_logger(
    name: str = LOGGER_NAME
) -> BoundLogger:

    """
    Return a logger backed by one shared logger manager.

    One log file per singleton instance.
    """

    global _aidis_logger

    with _singleton_lock:

        if _aidis_logger is None:

            _aidis_logger = DocumentIntelligenceLogger()

        return _aidis_logger.get_logger(name)




def shutdown_aidis_logger() -> None:

    """
    Close the shared logger and reset the singleton.
    """

    global _aidis_logger

    with _singleton_lock:

        if _aidis_logger is not None:

            _aidis_logger.close()

            _aidis_logger = None
