"""Tests for TTS backend infrastructure."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from openjarvis.core.registry import TTSRegistry
from openjarvis.speech.tts import TTSResult

# ---------------------------------------------------------------------------
# TTSResult tests
# ---------------------------------------------------------------------------


def test_tts_result_dataclass():
    result = TTSResult(
        audio=b"fake-audio-bytes",
        format="mp3",
        duration_seconds=3.5,
        voice_id="jarvis-v1",
    )
    assert result.audio == b"fake-audio-bytes"
    assert result.format == "mp3"
    assert result.duration_seconds == 3.5


def test_tts_result_save(tmp_path):
    result = TTSResult(audio=b"fake-mp3-data", format="mp3")
    out = result.save(tmp_path / "test.mp3")
    assert out.exists()
    assert out.read_bytes() == b"fake-mp3-data"


# ---------------------------------------------------------------------------
# Cartesia backend tests
# ---------------------------------------------------------------------------


def test_cartesia_registered():
    from openjarvis.speech.cartesia_tts import CartesiaTTSBackend

    TTSRegistry.register_value("cartesia", CartesiaTTSBackend)
    assert TTSRegistry.contains("cartesia")


def test_cartesia_synthesize():
    from openjarvis.speech.cartesia_tts import CartesiaTTSBackend

    backend = CartesiaTTSBackend(api_key="fake-key")

    with patch(
        "openjarvis.speech.cartesia_tts._cartesia_synthesize",
        return_value=b"fake-audio-mp3-bytes",
    ):
        result = backend.synthesize("Hello world", voice_id="test-voice")

    assert result.audio == b"fake-audio-mp3-bytes"
    assert result.format == "mp3"
    assert result.voice_id == "test-voice"


def test_cartesia_default_model_is_current(monkeypatch):
    # Cartesia sunset the original "sonic" id (HTTP 400 "Model sunsetted");
    # the default must track a model the API still serves.
    monkeypatch.delenv("CARTESIA_MODEL", raising=False)
    from openjarvis.speech.cartesia_tts import CartesiaTTSBackend

    backend = CartesiaTTSBackend(api_key="fake-key")
    assert backend._model == "sonic-3"


def test_cartesia_model_env_override(monkeypatch):
    monkeypatch.setenv("CARTESIA_MODEL", "sonic-turbo")
    from openjarvis.speech.cartesia_tts import CartesiaTTSBackend

    assert CartesiaTTSBackend(api_key="fake-key")._model == "sonic-turbo"
    # An explicit constructor argument still wins over the environment.
    assert CartesiaTTSBackend(api_key="fake-key", model="sonic-2")._model == "sonic-2"


@pytest.mark.parametrize("speed", [1.0, 1.25])
def test_cartesia_request_sends_current_model_and_api_version(speed):
    from openjarvis.speech import cartesia_tts

    captured: dict = {}

    class _Resp:
        content = b"audio-bytes"

        def raise_for_status(self):
            return None

    def fake_post(url, *, headers, json, timeout):
        captured.update(url=url, headers=headers, json=json)
        return _Resp()

    with patch.object(cartesia_tts.httpx, "post", side_effect=fake_post):
        out = cartesia_tts._cartesia_synthesize(
            "fake-key", "Hello", "voice-1", speed=speed
        )

    assert out == b"audio-bytes"
    assert captured["url"].endswith("/tts/bytes")
    assert captured["json"]["model_id"] == "sonic-3"
    assert captured["headers"]["Cartesia-Version"] == "2025-04-16"
    assert "speed" not in captured["json"]
    if speed != 1.0:
        assert captured["json"]["generation_config"] == {"speed": speed}


# ---------------------------------------------------------------------------
# OpenAI TTS backend tests
# ---------------------------------------------------------------------------


def test_openai_tts_registered():
    from openjarvis.speech.openai_tts import OpenAITTSBackend

    TTSRegistry.register_value("openai_tts", OpenAITTSBackend)
    assert TTSRegistry.contains("openai_tts")


def test_openai_tts_synthesize():
    from openjarvis.speech.openai_tts import OpenAITTSBackend

    backend = OpenAITTSBackend(api_key="fake-key")

    with patch(
        "openjarvis.speech.openai_tts._openai_tts_request",
        return_value=b"fake-openai-audio",
    ):
        result = backend.synthesize("Hello", voice_id="nova")

    assert result.audio == b"fake-openai-audio"
    assert result.voice_id == "nova"


# ---------------------------------------------------------------------------
# ElevenLabs backend tests
# ---------------------------------------------------------------------------


def test_elevenlabs_registered():
    from openjarvis.speech.elevenlabs_tts import ElevenLabsTTSBackend

    TTSRegistry.register_value("elevenlabs", ElevenLabsTTSBackend)
    assert TTSRegistry.contains("elevenlabs")


def test_elevenlabs_health_requires_key(monkeypatch):
    from openjarvis.speech.elevenlabs_tts import ElevenLabsTTSBackend

    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    assert ElevenLabsTTSBackend().health() is False
    assert ElevenLabsTTSBackend(api_key="fake-key").health() is True


def test_elevenlabs_default_uses_george_replacement(monkeypatch):
    from openjarvis.speech.elevenlabs_tts import ElevenLabsTTSBackend

    monkeypatch.delenv("ELEVENLABS_VOICE_ID", raising=False)
    backend = ElevenLabsTTSBackend(api_key="fake-key")
    with patch(
        "openjarvis.speech.elevenlabs_tts._elevenlabs_synthesize",
        return_value=b"fake-mp3",
    ) as synth:
        result = backend.synthesize("Hello")

    assert synth.call_args.kwargs["voice_id"] == "6WwXjDDEMyNmFG95zycZ"
    assert result.voice_id == "6WwXjDDEMyNmFG95zycZ"


def test_elevenlabs_synthesize_mp3():
    from openjarvis.speech.elevenlabs_tts import ElevenLabsTTSBackend

    backend = ElevenLabsTTSBackend(api_key="fake-key")
    with patch(
        "openjarvis.speech.elevenlabs_tts._elevenlabs_synthesize",
        return_value=b"fake-mp3",
    ) as synth:
        result = backend.synthesize("Hello", voice_id="abc123XYZ")

    assert result.audio == b"fake-mp3"
    assert result.format == "mp3"
    assert result.voice_id == "abc123XYZ"
    assert synth.call_args.kwargs["voice_id"] == "abc123XYZ"


def test_elevenlabs_synthesize_wav_wraps_pcm():
    import io
    import wave

    from openjarvis.speech.elevenlabs_tts import ElevenLabsTTSBackend

    pcm = b"\x00\x01" * 100
    backend = ElevenLabsTTSBackend(api_key="fake-key")
    with patch(
        "openjarvis.speech.elevenlabs_tts._elevenlabs_synthesize",
        return_value=pcm,
    ) as synth:
        result = backend.synthesize("Hello", output_format="wav")

    assert synth.call_args.kwargs["output_format"] == "wav"
    assert result.format == "wav"
    assert result.sample_rate == 24000
    with wave.open(io.BytesIO(result.audio)) as wf:
        assert wf.getframerate() == 24000
        assert wf.getnchannels() == 1
        assert wf.readframes(wf.getnframes()) == pcm


@pytest.mark.parametrize(
    ("voice_id", "expected"),
    [("", "envVoice123"), ("explicitVoice456", "explicitVoice456")],
)
def test_elevenlabs_explicit_voice_takes_precedence(monkeypatch, voice_id, expected):
    from openjarvis.speech.elevenlabs_tts import ElevenLabsTTSBackend

    monkeypatch.setenv("ELEVENLABS_VOICE_ID", "envVoice123")
    backend = ElevenLabsTTSBackend(api_key="fake-key")
    with patch(
        "openjarvis.speech.elevenlabs_tts._elevenlabs_synthesize",
        return_value=b"fake-mp3",
    ) as synth:
        backend.synthesize("Hello", voice_id=voice_id)

    assert synth.call_args.kwargs["voice_id"] == expected


def test_elevenlabs_speed_is_clamped():
    from openjarvis.speech.elevenlabs_tts import _elevenlabs_synthesize

    with patch("openjarvis.speech.elevenlabs_tts.httpx.post") as post:
        post.return_value.content = b"audio"
        _elevenlabs_synthesize("key", "Hello", voice_id="v", speed=2.0)
        _elevenlabs_synthesize("key", "Hello", voice_id="v", speed=1.0)

    fast, normal = post.call_args_list
    assert fast.kwargs["json"]["voice_settings"] == {"speed": 1.2}
    assert "voice_settings" not in normal.kwargs["json"]


def test_elevenlabs_missing_key_raises(monkeypatch):
    from openjarvis.speech.elevenlabs_tts import ElevenLabsTTSBackend

    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ELEVENLABS_API_KEY"):
        ElevenLabsTTSBackend().synthesize("Hello")
