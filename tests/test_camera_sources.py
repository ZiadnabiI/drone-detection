"""Unit tests for Picamera2 vs USB FrameSource abstraction and factory."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from src.camera.stream import (
    CameraStream,
    OpenCVFrameSource,
    Picamera2FrameSource,
    create_frame_source,
)
from src.config import CameraConfig


def test_create_frame_source_factory() -> None:
    csi_cfg = CameraConfig(camera_id="cam_csi", source_type="picamera2", source=0)
    usb_cfg = CameraConfig(
        camera_id="cam_usb",
        source_type="usb",
        source=2,
        width=1280,
        height=720,
        fps=15.0,
        fourcc="MJPG",
    )
    assert isinstance(create_frame_source(csi_cfg), Picamera2FrameSource)
    assert isinstance(create_frame_source(usb_cfg), OpenCVFrameSource)


def test_usb_source_forces_mjpg_1280x720_15fps(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_cap = MagicMock()
    fake_cap.isOpened.return_value = True
    fake_cap.get.side_effect = lambda prop: {
        cv2.CAP_PROP_FRAME_WIDTH: 1280.0,
        cv2.CAP_PROP_FRAME_HEIGHT: 720.0,
        cv2.CAP_PROP_FPS: 15.0,
    }.get(prop, 0.0)
    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    fake_cap.read.return_value = (True, fake_frame)

    captured_calls: list[tuple[object, ...]] = []

    def _fake_videocapture(*args: object) -> MagicMock:
        captured_calls.append(args)
        return fake_cap

    monkeypatch.setattr(cv2, "VideoCapture", _fake_videocapture)

    cfg = CameraConfig(
        camera_id="cam_left_usb",
        source_type="usb",
        source=0,
        backend="v4l2",
        width=1280,
        height=720,
        fps=15.0,
        fourcc="MJPG",
        buffer_size=1,
    )
    src = create_frame_source(cfg)
    assert src.open() is True
    assert captured_calls[0] == (0, cv2.CAP_V4L2)

    mjpg_fourcc = float(cv2.VideoWriter_fourcc(*"MJPG"))
    fake_cap.set.assert_any_call(cv2.CAP_PROP_BUFFERSIZE, 1.0)
    fake_cap.set.assert_any_call(cv2.CAP_PROP_FOURCC, mjpg_fourcc)
    fake_cap.set.assert_any_call(cv2.CAP_PROP_FRAME_WIDTH, 1280.0)
    fake_cap.set.assert_any_call(cv2.CAP_PROP_FRAME_HEIGHT, 720.0)
    fake_cap.set.assert_any_call(cv2.CAP_PROP_FPS, 15.0)

    ok, frame = src.read()
    assert ok is True
    assert frame is not None and frame.shape == (720, 1280, 3)

    src.release()
    fake_cap.release.assert_called_once()


def test_picamera2_source_mocked_returns_bgr_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    sample_bgr = np.full((720, 1280, 3), 42, dtype=np.uint8)
    cam_instance = MagicMock()
    cam_instance.create_video_configuration.return_value = {"configured": True}
    cam_instance.capture_array.return_value = sample_bgr

    constructor_calls: list[int] = []

    def _fake_picamera2(camera_num: int = 0) -> MagicMock:
        constructor_calls.append(camera_num)
        return cam_instance

    fake_module = SimpleNamespace(Picamera2=_fake_picamera2)
    monkeypatch.setitem(sys.modules, "picamera2", fake_module)

    cfg = CameraConfig(
        camera_id="cam_center_csi",
        source_type="picamera2",
        source=0,
        width=1280,
        height=720,
        fps=15.0,
        buffer_size=1,
    )
    src = Picamera2FrameSource(cfg)
    assert src.open() is True
    assert constructor_calls == [0]

    cam_instance.create_video_configuration.assert_called_once()
    kwargs = cam_instance.create_video_configuration.call_args.kwargs
    assert kwargs["main"] == {"size": (1280, 720), "format": "RGB888"}
    assert kwargs["controls"]["FrameRate"] == 15.0
    cam_instance.configure.assert_called_once_with({"configured": True})
    cam_instance.start.assert_called_once()

    ok, frame = src.read()
    assert ok is True
    assert frame is not None
    assert frame.shape == (720, 1280, 3)
    assert frame.dtype == np.uint8
    assert frame.flags["C_CONTIGUOUS"] is True

    src.release()
    cam_instance.stop.assert_called_once()
    cam_instance.close.assert_called_once()


def test_camera_stream_accepts_injected_frame_source() -> None:
    dummy = np.ones((64, 64, 3), dtype=np.uint8)
    fake_source = MagicMock()
    fake_source.is_opened = True
    fake_source.fps = 15.0
    fake_source.open.return_value = True
    fake_source.read.return_value = (True, dummy)
    fake_source.rewind.return_value = False

    cfg = CameraConfig(camera_id="cam_mock", source_type="picamera2", source=0, fps=15.0)
    with CameraStream(cfg, source=fake_source) as stream:
        pkt = stream.read(timeout_s=1.0)
        assert pkt is not None
        assert pkt.camera_id == "cam_mock"
        assert pkt.frame.shape == (64, 64, 3)
    fake_source.release.assert_called_once()
