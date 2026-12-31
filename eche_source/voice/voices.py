"""Voice catalog interface (owner: Rivet)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Voice:
    id: str
    name: str
    engine: str
    description: str


def list_voices() -> list[Voice]:
    raise NotImplementedError("Implemented by Rivet")


def default_voice_id() -> str:
    raise NotImplementedError("Implemented by Rivet")
