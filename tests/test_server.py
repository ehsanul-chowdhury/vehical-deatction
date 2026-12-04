"""Tests for the server-side helpers: password redaction and the deliberately
narrow source validation that guards the browser picker."""
import os

import pytest

from src.server import parse_source, redact


# -- redact ----------------------------------------------------------------

def test_redact_hides_rtsp_password():
    assert redact("rtsp://admin:secret@192.168.1.64:554/live") == \
        "rtsp://admin:***@192.168.1.64:554/live"


def test_redact_passthrough_and_none():
    assert redact("rtsp://192.168.1.64:554/live") == "rtsp://192.168.1.64:554/live"
    assert redact(0) == "0"
    assert redact(None) == ""


# -- parse_source ----------------------------------------------------------

def test_parse_source_webcam_index():
    assert parse_source("0") == 0
    assert parse_source(" 2 ") == 2


@pytest.mark.parametrize("url", [
    "rtsp://192.168.1.64:554/live",
    "rtsps://host/live",
    "http://host/stream",
    "https://host/stream",
])
def test_parse_source_accepts_stream_urls(url):
    assert parse_source(url) == url


def test_parse_source_empty_rejected():
    with pytest.raises(ValueError):
        parse_source("")


def test_parse_source_rejects_escape_and_nonvideo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # A traversal outside the project directory is refused.
    with pytest.raises(ValueError, match="project directory"):
        parse_source("../../etc/passwd")
    # A path inside the project but not a video file is refused.
    (tmp_path / "notes.txt").write_text("hi")
    with pytest.raises(ValueError):
        parse_source("notes.txt")


def test_parse_source_accepts_local_video(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\x00")
    assert parse_source("clip.mp4") == str(clip.resolve())
