"""Deterministic provider for local development, demos and tests.

It echoes the last user message, so there are no network calls and no API key.
Token counts are whitespace word counts: a stand-in, not a real tokenizer.
"""

from __future__ import annotations

import hashlib
import time

from llm_gateway.schemas import ChatRequest, ChatResponse, Choice, Message, Usage


class FakeProvider:
    def __init__(self, name: str = "fake") -> None:
        self.name = name

    async def complete(self, req: ChatRequest) -> ChatResponse:
        last_user = next((m.content for m in reversed(req.messages) if m.role == "user"), "")
        text = f"echo: {last_user}"
        if req.max_tokens is not None:
            text = " ".join(text.split()[: req.max_tokens])
        prompt_tokens = sum(len(m.content.split()) for m in req.messages)
        completion_tokens = len(text.split())
        digest = hashlib.sha256(text.encode()).hexdigest()[:24]
        return ChatResponse(
            id=f"chatcmpl-fake-{digest}",
            created=int(time.time()),
            model=req.model,
            choices=[Choice(message=Message(role="assistant", content=text))],
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )

    async def aclose(self) -> None:
        return None
