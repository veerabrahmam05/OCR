"""Local models through Ollama, with JSON-schema constrained output."""

from __future__ import annotations

from collections.abc import Sequence

import ollama

from ocr_pipeline.config import OllamaSettings
from ocr_pipeline.llm.providers.base import (
    LLMProvider,
    LLMResponse,
    LLMTruncated,
    PageImage,
)


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(self, settings: OllamaSettings, client: ollama.Client | None = None):
        if not settings.model:
            raise ValueError('no Ollama model configured: set [llm.ollama].model, e.g. "qwen2.5:7b"')
        self.model = settings.model
        self.num_ctx = settings.num_ctx
        self.think = settings.think
        self.max_input_tokens = settings.max_input_tokens
        self.max_output_tokens = settings.max_output_tokens
        self.client = client or ollama.Client(host=settings.base_url)

    def check_images(self) -> None:
        try:
            info = self.client.show(self.model)
        except Exception as e:
            raise ValueError(f"cannot query Ollama model {self.model!r}: {e}") from e
        capabilities = getattr(info, "capabilities", None)
        if capabilities is not None and "vision" not in capabilities:
            raise ValueError(
                f"Ollama model {self.model!r} cannot read images (capabilities: "
                f"{', '.join(capabilities) or 'none'}); use a vision model or set page images to off"
            )

    def complete_json(
        self, system: str, user: str, schema: dict, images: Sequence[PageImage] = ()
    ) -> LLMResponse:
        extra = {} if self.think is None else {"think": self.think}
        message: dict = {"role": "user", "content": user}
        if images:
            # Ollama takes images as a list on the message; the prompt names their pages.
            message["images"] = [img.data for img in images]
        # Streamed: tokens keep arriving while the model works, so proxies and tunnels
        # in front of a remote Ollama (e.g. Cloudflare's ~100 s idle limit) do not cut
        # off a long generation. The last chunk carries the stop reason and counts.
        stream = self.client.chat(
            model=self.model,
            messages=[{"role": "system", "content": system}, message],
            format=schema,
            options={
                "num_ctx": self.num_ctx,
                "num_predict": self.max_output_tokens,
                "temperature": 0,  # extraction, not creativity
                # Some models ship a presence penalty (qwen3.5: 1.5); extraction must be
                # free to repeat values, e.g. the same amount in a line and the total.
                "presence_penalty": 0,
            },
            stream=True,
            **extra,
        )
        parts: list[str] = []
        last = None
        for chunk in stream:
            parts.append(chunk.message.content or "")
            last = chunk
        if last is None:
            raise LLMTruncated("Ollama returned an empty stream")
        if last.done_reason == "length":
            raise LLMTruncated(
                f"output hit num_predict={self.max_output_tokens}; raise [llm.ollama].max_output_tokens"
            )
        return LLMResponse(
            text="".join(parts),
            model=last.model or self.model,
            input_tokens=last.prompt_eval_count or 0,
            output_tokens=last.eval_count or 0,
        )
