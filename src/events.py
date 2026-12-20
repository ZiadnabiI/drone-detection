"""Structured JSON detection event schema and emitter interfaces.

Strictly scoped to Computer Vision perception outputs (stdout JSON lines,
optional UDP datagram, optional Serial port line). No actuation or control logic.
"""

from __future__ import annotations

import json
import logging
import socket
import sys
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import TextIO

from src.config import EmitterConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class DetectionEvent:
    """Structured perception event emitted for confirmed (or diagnostic) tracks."""

    timestamp_iso: str
    timestamp_s: float
    camera_id: str
    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    center_uv: tuple[float, float]
    azimuth_deg: float
    elevation_deg: float
    hits_in_window: int
    window_size: int
    confirmed: bool
    mode: str

    @classmethod
    def now_iso(cls) -> str:
        """Return current UTC time as ISO-8601 string with millisecond precision."""
        return datetime.now(timezone.utc).isoformat(timespec="milliseconds")

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["confidence"] = round(self.confidence, 4)
        data["bbox_xyxy"] = [round(v, 2) for v in self.bbox_xyxy]
        data["center_uv"] = [round(v, 2) for v in self.center_uv]
        data["azimuth_deg"] = round(self.azimuth_deg, 2)
        data["elevation_deg"] = round(self.elevation_deg, 2)
        data["timestamp_s"] = round(self.timestamp_s, 4)
        return data

    def to_json(self) -> str:
        """Serialize event as compact single-line JSON."""
        return json.dumps(self.to_dict(), separators=(",", ":"))


class EventEmitter(ABC):
    """Base interface for emitting structured :class:`DetectionEvent` objects."""

    @abstractmethod
    def emit(self, event: DetectionEvent) -> None:
        """Emit a single detection event."""

    def close(self) -> None:
        """Release any underlying transport resources."""


class StdoutEmitter(EventEmitter):
    """Writes one JSON object per line to stdout (or a custom stream)."""

    def __init__(self, stream: TextIO | None = None) -> None:
        self._stream: TextIO = stream if stream is not None else sys.stdout

    def emit(self, event: DetectionEvent) -> None:
        self._stream.write(event.to_json() + "\n")
        self._stream.flush()


class UdpEmitter(EventEmitter):
    """Sends UTF-8 JSON line datagrams to a UDP endpoint."""

    def __init__(self, host: str, port: int) -> None:
        self._target = (host, int(port))
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        logger.info("UDP event emitter configured for %s:%d", host, port)

    def emit(self, event: DetectionEvent) -> None:
        payload = (event.to_json() + "\n").encode("utf-8")
        try:
            self._socket.sendto(payload, self._target)
        except OSError as exc:
            logger.warning("Failed to send UDP detection event: %s", exc)

    def close(self) -> None:
        self._socket.close()


class SerialEmitter(EventEmitter):
    """Writes UTF-8 JSON lines over a serial port using ``pyserial``."""

    def __init__(self, port: str, baudrate: int = 115200, timeout_s: float = 0.1) -> None:
        try:
            import serial  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "pyserial is required for SerialEmitter. Install with: pip install pyserial"
            ) from exc

        self._port_name = port
        self._serial = serial.Serial(
            port=port,
            baudrate=baudrate,
            timeout=timeout_s,
            write_timeout=timeout_s,
        )
        logger.info("Serial event emitter opened on %s @ %d baud", port, baudrate)

    def emit(self, event: DetectionEvent) -> None:
        payload = (event.to_json() + "\n").encode("utf-8")
        try:
            self._serial.write(payload)
        except Exception as exc:  # pyserial raises SerialException / SerialTimeoutException
            logger.warning(
                "Failed to write serial detection event on %s: %s",
                self._port_name,
                exc,
            )

    def close(self) -> None:
        if self._serial and self._serial.is_open:
            self._serial.close()


class CompositeEmitter(EventEmitter):
    """Fan-out emitter dispatching each event to multiple configured backends."""

    def __init__(self, emitters: list[EventEmitter]) -> None:
        self._emitters = emitters

    def emit(self, event: DetectionEvent) -> None:
        for emitter in self._emitters:
            emitter.emit(event)

    def close(self) -> None:
        for emitter in self._emitters:
            try:
                emitter.close()
            except Exception as exc:
                logger.warning("Error closing emitter %s: %s", type(emitter).__name__, exc)


def build_emitter(config: EmitterConfig) -> CompositeEmitter:
    """Construct a :class:`CompositeEmitter` from :class:`EmitterConfig`."""
    emitters: list[EventEmitter] = []
    if config.stdout:
        emitters.append(StdoutEmitter())
    if config.udp.enabled:
        emitters.append(UdpEmitter(config.udp.host, config.udp.port))
    if config.serial.enabled:
        if not config.serial.port:
            raise ValueError("emitters.serial.port must be set when serial.enabled is true")
        emitters.append(
            SerialEmitter(
                port=config.serial.port,
                baudrate=config.serial.baudrate,
                timeout_s=config.serial.timeout_s,
            )
        )
    return CompositeEmitter(emitters)
