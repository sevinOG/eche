# Written for Eche; design follows Waerhouse f8f1490. No Waerhouse imports.
"""Chat provider slots. Importable without Qt or core.runtime."""

from core.providers.registry import (
    SLOT_ORDER,
    SLOTS,
    Slot,
    backend_for_slot,
    base_for,
    fetch_models,
    is_chat_id,
    is_openai_rest,
    key_for,
    models_for,
    slot_for_backend,
)

__all__ = (
    "SLOT_ORDER",
    "SLOTS",
    "Slot",
    "backend_for_slot",
    "base_for",
    "fetch_models",
    "is_chat_id",
    "is_openai_rest",
    "key_for",
    "models_for",
    "slot_for_backend",
)
