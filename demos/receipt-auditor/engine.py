"""Runtime selection for the receipt auditor demo."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from wepm_backend import MockWePMBackend, ResidentWePMBackend


def create_backend(*, model: str, device: str, mock: bool, embedding_dim: int) -> Any:
    if mock:
        return MockWePMBackend(embedding_dim=embedding_dim)
    return ResidentWePMBackend(model=model, device=device, embedding_dim=embedding_dim)


def image_content(path: Path, text: str = "") -> list[dict[str, str]]:
    content: list[dict[str, str]] = [{"type": "image", "path": str(path)}]
    if text:
        content.append({"type": "text", "text": text})
    return content
