"""Eche Discord voice-chat subsystem.

See CONTRACT.md for module ownership and interfaces.
"""

from __future__ import annotations

PCM_SAMPLE_RATE = 48000
PCM_CHANNELS = 2
PCM_SAMPLE_WIDTH = 2  # s16le (signed 16-bit little-endian)
PCM_FRAME_MS = 20
PCM_FRAME_BYTES = PCM_SAMPLE_RATE * PCM_CHANNELS * PCM_SAMPLE_WIDTH * PCM_FRAME_MS // 1000  # 3840
