
"""Project-specific exception with consistent source and traceback metadata."""

from __future__ import annotations

import sys
import traceback

from pathlib import Path
from types import ModuleType, TracebackType
from typing import Optional, Tuple, Type, Union


ExceptionInfo = Tuple[
    Optional[Type[BaseException]],
    Optional[BaseException],
    Optional[TracebackType],
]


class DocumentIntelligenceException(Exception):
    """Wrap an application error while retaining useful diagnostics."""

    def __init__(
        self,
        error_message: object,
        error_details: Union[BaseException, ModuleType, None] = None,
    ) -> None:

        self.error_message = str(error_message)

        # Initialize the parent Exception class.
        super().__init__(self.error_message)

        exc_type, exc_value, exc_tb = self._resolve_exception_info(
            error_details
        )

        self.original_exception = exc_value

        # Find the last traceback frame.
        last_tb = exc_tb

        while last_tb is not None and last_tb.tb_next is not None:
            last_tb = last_tb.tb_next

        self.file_name = (
            last_tb.tb_frame.f_code.co_filename
            if last_tb is not None
            else "<unknown>"
        )

        self.lineno = (
            last_tb.tb_lineno
            if last_tb is not None
            else -1
        )

        self.traceback_str = (
            "".join(
                traceback.format_exception(
                    exc_type, exc_value, exc_tb
                )
            ).rstrip()
            if exc_type is not None and exc_value is not None
            else ""
        )

    def log_fields(self) -> dict[str, object]:
        """Return diagnostic fields for structured logging."""

        error = self.original_exception

        if error is None:
            return {"error_type": type(self).__name__}

        fields: dict[str, object] = {
            "error_type": type(error).__name__
        }

        frames = traceback.extract_tb(error.__traceback__)

        if frames:
            fields["source"] = (
                f"{Path(self.file_name).name}:{self.lineno}"
            )

            fields["traceback_frames"] = [
                {
                    "file": Path(frame.filename).name,
                    "line": frame.lineno,
                    "function": frame.name,
                }
                for frame in frames
            ]

        cause = error.__cause__

        if cause is None and not error.__suppress_context__:
            cause = error.__context__

        if cause is not None:
            fields["cause_type"] = type(cause).__name__

            cause_frames = traceback.extract_tb(cause.__traceback__)

            if cause_frames:
                origin = cause_frames[-1]

                fields["cause_source"] = (
                    f"{Path(origin.filename).name}:{origin.lineno}"
                )

        return fields

    @staticmethod
    def _resolve_exception_info(
        error_details: Union[BaseException, ModuleType, None]
    ) -> ExceptionInfo:

        # Case 1: An actual exception object was provided.
        if isinstance(error_details, BaseException):
            return (
                type(error_details),
                error_details,
                error_details.__traceback__,
            )

        # Case 2: An object such as sys was provided.
        if error_details is not None:
            exc_info = getattr(error_details, "exc_info", None)

            if callable(exc_info):
                details = exc_info()

                if (
                    isinstance(details, tuple)
                    and len(details) == 3
                ):
                    exc_type, exc_value, exc_tb = details

                    if (
                        (exc_type is None or isinstance(exc_type, type))
                        and (
                            exc_value is None
                            or isinstance(exc_value, BaseException)
                        )
                        and (
                            exc_tb is None
                            or isinstance(exc_tb, TracebackType)
                        )
                    ):
                        return exc_type, exc_value, exc_tb

        # Case 3: Use the currently handled exception.
        return sys.exc_info()

    def __str__(self) -> str:
        return (
            f"Error in [{Path(self.file_name).name}] "
            f"at line [{self.lineno}] | "
            f"Message: {self.error_message}"
        )

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}("
            f"file={self.file_name!r}, "
            f"line={self.lineno}, "
            f"message={self.error_message!r})"
        )
