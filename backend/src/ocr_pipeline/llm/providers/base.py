"""Provider interface: one call, a JSON schema in, schema-conforming JSON text out."""

from __future__ import annotations

import base64
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass


class LLMError(RuntimeError):
    """Base class for provider failures the extractor should report, not retry blindly."""


class LLMRefusal(LLMError):
    pass


class LLMTruncated(LLMError):
    """Output hit the token cap; the JSON is incomplete."""


@dataclass(frozen=True)
class LLMResponse:
    text: str  # JSON text
    model: str  # the model that actually answered (may differ after a fallback)
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(frozen=True)
class PageImage:
    """A rendered page sent alongside the text, so the model can see the layout."""

    page_number: int
    data: bytes  # encoded image
    media_type: str = "image/jpeg"

    @property
    def base64(self) -> str:
        return base64.b64encode(self.data).decode("ascii")


class LLMProvider(ABC):
    name: str
    model: str
    max_input_tokens: int
    max_output_tokens: int

    @abstractmethod
    def complete_json(
        self, system: str, user: str, schema: dict, images: Sequence[PageImage] = ()
    ) -> LLMResponse:
        """Return JSON text that conforms to ``schema`` (a strict schema from llm.schema).

        ``images`` are page images, in page order, sent before the text.
        """

    def check_images(self) -> None:
        """Raise ValueError if the model cannot take images. Default: assume it can."""
