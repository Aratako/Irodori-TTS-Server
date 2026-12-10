from __future__ import annotations

import asyncio
import base64
import json
import logging
import threading

import pytest
import torch
from fastapi.testclient import TestClient

from irodori_openai_tts import app as main
from irodori_openai_tts.runtime import RuntimeLoadTimeoutError
from irodori_openai_tts.voices import VoiceRegistry
from irodori_tts.inference_runtime import SamplingResult


class FakeRuntime:
    def __init__(self, exc: BaseException | None = None) -> None:
        self.exc = exc
        self.requests = []
        self.texts: list[str] = []
        self.thread_ids: list[int] = []
        self.batch_sizes: list[int] = []
        self.predicted_texts: list[str] = []

    def predict_seconds(self, req, *, log_fn=None):
        self.predicted_texts.append(req.text)
        if self.exc is not None:
            raise self.exc
        return len(req.text) / 10

    def synthesize_batch(self, reqs, *, log_fn=None):
        self.batch_sizes.append(len(reqs))
        return [self.synthesize(r, log_fn=log_fn) for r in reqs]

    def synthesize(self, req, *, log_fn=None):
        self.requests.append(req)
        self.texts.append(req.text)
        self.thread_ids.append(threading.get_ident())
        if self.exc is not None:
            raise self.exc
        if log_fn is not None:
            log_fn("fake synthesize")
        audio = torch.zeros(1, max(1, len(req.text)) * 10)
        return SamplingResult(
            audio=audio,
            audios=[audio],
            sample_rate=1000,
            stage_timings=[],
            total_to_decode=0.1,
            used_seed=123,
            messages=[],
        )


class FakeRuntimeManager:
    def __init__(self, runtime=None, exc: BaseException | None = None) -> None:
        self.runtime = runtime
        self.exc = exc
        self.checkpoint_path = None
        self.is_loaded = runtime is not None
        self.is_loading = exc is not None
        self.thread_ids: list[int] = []

    def get(self):
        self.thread_ids.append(threading.get_ident())
        if self.exc is not None:
            raise self.exc
        return self.runtime


class NeverAvailableSemaphore:
    async def acquire(self):
        await asyncio.sleep(1)

    def release(self):
        raise AssertionError("release should not be called when acquire times out")


class RecordingSemaphore:
    def __init__(self) -> None:
        self.released = False

    async def acquire(self):
        return True

    def release(self):
        self.released = True


def sse_events(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = block.splitlines()
        event = next(line.removeprefix("event: ") for line in lines if line.startswith("event: "))
        data = next(line.removeprefix("data: ") for line in lines if line.startswith("data: "))
        events.append((event, json.loads(data)))
    return events


def test_health_does_not_load_model(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager())

    response = TestClient(main.app).get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["runtime"]["loaded"] is False
    assert body["runtime"]["loading"] is False
    assert body["runtime"]["max_concurrent_synthesis"] == 1
    assert body["runtime"]["synthesis_wait_timeout"] == 300.0
    assert body["voices"]["dir_exists"] is True
    assert body["defaults"]["chunk_min_chars"] == main.settings.default_chunk_min_chars
    assert body["defaults"]["first_sentence_chunk_min_chars"] is None


def test_health_reports_batching_settings(monkeypatch):
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager())
    monkeypatch.setattr(main.settings, "max_batch_size", 4)
    monkeypatch.setattr(main.settings, "batch_wait_ms", 15.0)

    body = TestClient(main.app).get("/health").json()

    assert body["runtime"]["max_batch_size"] == 4
    assert body["runtime"]["batch_wait_ms"] == 15.0


def test_models_lists_configured_model():
    response = TestClient(main.app).get("/v1/models")

    assert response.status_code == 200
    data = response.json()["data"]
    assert len(data) == 1
    assert data[0]["id"] == main.settings.model_name


@pytest.mark.parametrize(
    ("server_default", "request_options", "expected_steps"),
    [
        (None, {}, None),
        (None, {"irodori": {"num_steps": None}}, None),
        (40, {}, 40),
        (4, {}, 4),
        (None, {"num_steps": 8}, 8),
        (40, {"num_steps": 8}, 8),
        (40, {"irodori": {"num_steps": 4}}, 4),
        (40, {"num_steps": 8, "irodori": {"num_steps": 1}}, 1),
        (40, {"num_steps": 8, "irodori": {"num_steps": None}}, 8),
    ],
)
def test_speech_sampling_step_precedence(
    monkeypatch, server_default, request_options, expected_steps
):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    monkeypatch.setattr(main.settings, "default_num_steps", server_default)

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            **request_options,
        },
    )

    assert response.status_code == 200
    assert len(runtime.requests) == 1
    assert runtime.requests[0].num_steps == expected_steps


def test_auth_required_when_api_key_is_configured(monkeypatch):
    monkeypatch.setattr(main.settings, "api_key", "secret")
    client = TestClient(main.app)

    missing = client.get("/v1/models")
    wrong = client.get("/v1/models", headers={"Authorization": "Bearer wrong"})
    ok = client.get("/v1/models", headers={"Authorization": "Bearer secret"})

    assert missing.status_code == 401
    assert wrong.status_code == 401
    assert ok.status_code == 200


def test_voice_upload_list_get_replace_delete(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "voice_registry", VoiceRegistry(main.settings))
    client = TestClient(main.app)

    created = client.post(
        "/v1/audio/voices",
        files={"file": ("sample.wav", b"old", "audio/wav")},
        data={"voice_id": "sample"},
    )
    listed = client.get("/v1/audio/voices")
    fetched = client.get("/v1/audio/voices/sample")
    replaced = client.put(
        "/v1/audio/voices/sample",
        files={"file": ("sample.flac", b"new", "audio/flac")},
    )
    deleted = client.delete("/v1/audio/voices/sample")
    missing = client.get("/v1/audio/voices/sample")

    assert created.status_code == 201
    assert created.json()["filename"] == "sample.wav"
    assert any(item["id"] == "sample" for item in listed.json()["data"])
    assert fetched.status_code == 200
    assert replaced.status_code == 200
    assert replaced.json()["filename"] == "sample.flac"
    assert not (tmp_path / "sample.wav").exists()
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert missing.status_code == 404


def test_voice_upload_rejects_duplicate_bad_id_and_bad_extension(monkeypatch):
    monkeypatch.setattr(main, "voice_registry", VoiceRegistry(main.settings))
    client = TestClient(main.app)

    assert (
        client.post(
            "/v1/audio/voices",
            files={"file": ("sample.wav", b"old", "audio/wav")},
            data={"voice_id": "sample"},
        ).status_code
        == 201
    )

    duplicate = client.post(
        "/v1/audio/voices",
        files={"file": ("sample.wav", b"old", "audio/wav")},
        data={"voice_id": "sample"},
    )
    bad_id = client.post(
        "/v1/audio/voices",
        files={"file": ("sample.wav", b"old", "audio/wav")},
        data={"voice_id": "../sample"},
    )
    bad_extension = client.post(
        "/v1/audio/voices",
        files={"file": ("sample.txt", b"text", "text/plain")},
        data={"voice_id": "text"},
    )

    assert duplicate.status_code == 409
    assert bad_id.status_code == 400
    assert bad_extension.status_code == 400


def test_speech_returns_503_when_model_is_loading(monkeypatch):
    monkeypatch.setattr(
        main,
        "runtime_manager",
        FakeRuntimeManager(exc=RuntimeLoadTimeoutError("Model is still loading.")),
    )

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "response_format": "wav",
        },
    )

    assert response.status_code == 503
    assert "Model is still loading" in response.json()["error"]["message"]


def test_speech_stream_format_sse_emits_audio_chunk(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "response_format": "wav",
            "stream_format": "sse",
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert runtime.texts == ["こんにちは。"]
    events = sse_events(response.text)
    assert [event for event, _data in events] == ["audio_chunk", "done"]
    audio_chunk = events[0][1]
    assert audio_chunk["index"] == 0
    assert audio_chunk["text"] == "こんにちは。"
    assert audio_chunk["format"] == "wav"
    assert audio_chunk["media_type"] == "audio/wav"
    assert audio_chunk["seed"] == 123
    assert audio_chunk["total_to_decode"] == 0.1
    assert base64.b64decode(audio_chunk["audio_base64"]).startswith(b"RIFF")
    assert events[1][1] == {"chunks": 1}


def test_speech_rejects_unknown_stream_format_before_loading_runtime(monkeypatch):
    runtime = FakeRuntime()
    manager = FakeRuntimeManager(runtime=runtime)
    monkeypatch.setattr(main, "runtime_manager", manager)

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "stream_format": "jsonl",
        },
    )

    assert response.status_code == 400
    assert "stream_format" in response.json()["error"]["message"]
    assert manager.thread_ids == []
    assert runtime.texts == []


def test_speech_rejects_unsupported_model_before_loading_runtime(monkeypatch):
    runtime = FakeRuntime()
    manager = FakeRuntimeManager(runtime=runtime)
    monkeypatch.setattr(main, "runtime_manager", manager)

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "tts-1",
            "input": "こんにちは。",
            "voice": "none",
        },
    )

    assert response.status_code == 400
    assert "Unsupported model" in response.json()["error"]["message"]
    assert manager.thread_ids == []
    assert runtime.texts == []


def test_speech_rejects_whitespace_input_before_loading_runtime(monkeypatch):
    runtime = FakeRuntime()
    manager = FakeRuntimeManager(runtime=runtime)
    monkeypatch.setattr(main, "runtime_manager", manager)

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "   \n\t ",
            "voice": "none",
        },
    )

    assert response.status_code == 400
    assert "non-whitespace" in response.json()["error"]["message"]
    assert manager.thread_ids == []
    assert runtime.texts == []


def test_speech_rejects_unknown_response_format(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "response_format": "xyz",
        },
    )

    assert response.status_code == 400
    assert "Unsupported response_format" in response.json()["error"]["message"]
    assert runtime.texts == []


def test_speech_rejects_invalid_duration_scale_before_loading_runtime(monkeypatch):
    runtime = FakeRuntime()
    manager = FakeRuntimeManager(runtime=runtime)
    monkeypatch.setattr(main, "runtime_manager", manager)

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "irodori": {"duration_scale": 0},
        },
    )

    assert response.status_code == 400
    assert "duration_scale" in response.json()["error"]["message"]
    assert manager.thread_ids == []
    assert runtime.texts == []


def test_speech_rejects_invalid_duration_range_before_loading_runtime(monkeypatch):
    runtime = FakeRuntime()
    manager = FakeRuntimeManager(runtime=runtime)
    monkeypatch.setattr(main, "runtime_manager", manager)

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "irodori": {"min_seconds": 10, "max_seconds": 1},
        },
    )

    assert response.status_code == 400
    assert "max_seconds" in response.json()["error"]["message"]
    assert manager.thread_ids == []
    assert runtime.texts == []


@pytest.mark.parametrize(
    "field",
    ["duration_scale", "chunk_min_chars", "first_sentence_chunk_min_chars", "ref_normalize_db"],
)
def test_speech_rejects_invalid_top_level_numeric_extra_before_loading_runtime(
    monkeypatch,
    field,
):
    runtime = FakeRuntime()
    manager = FakeRuntimeManager(runtime=runtime)
    monkeypatch.setattr(main, "runtime_manager", manager)

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            field: "bad",
        },
    )

    assert response.status_code == 400
    assert field in response.json()["error"]["message"]
    assert manager.thread_ids == []
    assert runtime.texts == []


def test_speech_returns_400_when_runtime_rejects_request(monkeypatch):
    runtime = FakeRuntime(exc=ValueError("runtime validation failed"))
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "response_format": "wav",
        },
    )

    assert response.status_code == 400
    assert "runtime validation failed" in response.json()["error"]["message"]


def test_speech_returns_400_when_lora_adapter_is_missing(monkeypatch):
    runtime = FakeRuntime(exc=FileNotFoundError("LoRA adapter directory not found"))
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "irodori": {"lora_adapter": "/missing/adapter"},
        },
    )

    assert response.status_code == 400
    assert "LoRA adapter directory not found" in response.json()["error"]["message"]


def _speech(monkeypatch, body: dict):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    response = TestClient(main.app).post(
        "/v1/audio/speech", json={"model": "irodori-tts", "input": "こんにちは。", **body}
    )
    return response, runtime


def test_speech_passes_v5_conditions_and_guidance_to_the_request(monkeypatch):
    response, runtime = _speech(
        monkeypatch,
        {
            "voice": "none",
            "irodori": {
                "voice_caption": "落ち着いた大人の男性の声。",
                "style_caption": "明るく元気に話す。",
                "cfg_scale_voice": 2.0,
                "cfg_scale_style": 4.0,
                "cfg_scale_tag": 6.0,
                "cfg_min_t_tag": 0.6,
                "speaker_uncond_mode": "noise",
                "max_voice_len": 64,
                "max_style_len": 32,
            },
        },
    )

    assert response.status_code == 200
    request = runtime.requests[0]
    assert request.voice_caption == "落ち着いた大人の男性の声。"
    assert request.style_caption == "明るく元気に話す。"
    assert (request.cfg_scale_voice, request.cfg_scale_style, request.cfg_scale_tag) == (2, 4, 6)
    assert request.cfg_min_t_tag == 0.6
    assert request.cfg_min_t_voice == main.SamplingRequest(text="").cfg_min_t_voice
    assert request.speaker_uncond_mode == "noise"
    assert (request.max_voice_len, request.max_style_len) == (64, 32)
    assert request.uses_speaker is False


def test_speech_guidance_defaults_follow_the_settings(monkeypatch):
    monkeypatch.setattr(main.settings, "default_cfg_scale_style", 1.5)

    response, runtime = _speech(monkeypatch, {"voice": "none"})

    assert response.status_code == 200
    request = runtime.requests[0]
    assert request.cfg_scale_style == 1.5
    assert request.cfg_scale_voice == main.settings.default_cfg_scale_voice
    assert request.cfg_scale_tag == main.settings.default_cfg_scale_tag
    # Unset: the request leaves the limit to the checkpoint.
    assert request.max_seconds is None


@pytest.mark.parametrize(
    ("option", "replacement"),
    [
        ("caption", "voice_caption"),
        ("cfg_scale_caption", "cfg_scale_voice"),
        ("max_caption_len", "max_voice_len"),
        ("cfg_scale", "cfg_scale_"),
    ],
)
@pytest.mark.parametrize("nested", [True, False])
def test_speech_rejects_options_removed_in_v5(monkeypatch, option, replacement, nested):
    value = "明るい声" if option == "caption" else 3
    body = {"irodori": {option: value}} if nested else {option: value}

    response, runtime = _speech(monkeypatch, {"voice": "none", **body})

    assert response.status_code == 400
    message = response.json()["error"]["message"]
    assert option in message and replacement in message
    assert runtime.requests == []


def test_speech_rejects_the_joint_guidance_mode(monkeypatch):
    response, runtime = _speech(
        monkeypatch, {"voice": "none", "irodori": {"cfg_guidance_mode": "joint"}}
    )

    assert response.status_code == 422
    assert runtime.requests == []


def test_voice_caption_replaces_the_default_voice_but_not_a_requested_one(tmp_path, monkeypatch):
    (tmp_path / "speaker.wav").write_bytes(b"fake")
    monkeypatch.setattr(main.settings, "default_voice", "speaker")
    monkeypatch.setattr(main, "voice_registry", VoiceRegistry(main.settings))
    caption = {"irodori": {"voice_caption": "若い女性の明るい声。"}}

    response, runtime = _speech(monkeypatch, caption)
    assert response.status_code == 200
    assert runtime.requests[0].uses_speaker is False

    # Without a caption the default voice applies.
    response, runtime = _speech(monkeypatch, {})
    assert runtime.requests[0].ref_wav == str(tmp_path / "speaker.wav")

    # A requested voice is kept, so the runtime can report the conflict.
    response, runtime = _speech(monkeypatch, {"voice": "speaker", **caption})
    assert runtime.requests[0].ref_wav == str(tmp_path / "speaker.wav")
    assert runtime.requests[0].voice_caption == "若い女性の明るい声。"


def test_speech_continuation_reaches_the_request_and_is_not_chunked(monkeypatch):
    text = "一つ目の文です。二つ目の文です。三つ目の文です。"

    response, runtime = _speech(
        monkeypatch,
        {
            "input": text,
            "voice": "none",
            "irodori": {
                "original_text": "前の文です。",
                "continuation_wav": "/audio/previous.wav",
                "chunk_min_chars": 1,
            },
        },
    )

    assert response.status_code == 200
    assert runtime.texts == [text]
    assert runtime.requests[0].original_text == "前の文です。"
    assert runtime.requests[0].continuation_wav == "/audio/previous.wav"


def _duration(monkeypatch, body: dict, runtime: FakeRuntime | None = None):
    runtime = runtime or FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    response = TestClient(main.app).post(
        "/v1/audio/speech/duration",
        json={"model": "irodori-tts", "input": "こんにちは。", "voice": "none", **body},
    )
    return response, runtime


def test_duration_predicts_each_chunk_with_the_request_options_and_generates_nothing(monkeypatch):
    first, second = "一つ目の文です。", "二つ目の文です。"

    response, runtime = _duration(
        monkeypatch,
        {
            "input": first + second,
            "irodori": {"chunk_min_chars": 1, "style_caption": "明るく", "duration_scale": 1.1},
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "object": "audio.speech.duration",
        "seconds": 1.6,
        "chunks": [{"text": first, "seconds": 0.8}, {"text": second, "seconds": 0.8}],
    }
    assert runtime.predicted_texts == [first, second]
    assert runtime.requests == []


def test_duration_of_a_continuation_is_one_prediction_of_the_new_text(monkeypatch):
    text = "一つ目の文です。二つ目の文です。"

    response, runtime = _duration(
        monkeypatch,
        {
            "input": text,
            "irodori": {
                "original_text": "前の文です。",
                "continuation_wav": "/audio/previous.wav",
                "chunk_min_chars": 1,
            },
        },
    )

    assert response.status_code == 200
    assert [chunk["text"] for chunk in response.json()["chunks"]] == [text]
    assert runtime.predicted_texts == [text]


def test_duration_reports_request_errors_and_a_loading_model(monkeypatch):
    response, runtime = _duration(monkeypatch, {"irodori": {"duration_scale": 0}})
    assert response.status_code == 400
    assert runtime.predicted_texts == []

    response, _ = _duration(monkeypatch, {}, runtime=FakeRuntime(exc=ValueError("text too long")))
    assert response.status_code == 400
    assert "text too long" in response.json()["error"]["message"]

    monkeypatch.setattr(
        main, "runtime_manager", FakeRuntimeManager(exc=RuntimeLoadTimeoutError("loading"))
    )
    response = TestClient(main.app).post(
        "/v1/audio/speech/duration",
        json={"model": "irodori-tts", "input": "こんにちは。", "voice": "none"},
    )
    assert response.status_code == 503


def test_chunking_keeps_free_form_tags_whole_and_rebalances_scoped_tags():
    def split(text, min_chars=1):
        return main._split_text_for_speech(text, min_chars=min_chars)

    # No split at the comma inside a free-form tag.
    assert split("[calm, matter-of-fact]手続きは以上です。[pause]次です。") == [
        "[calm, matter-of-fact]手続きは以上です。",
        "[pause]次です。",
    ]
    # A scope that is open at a split is closed there and reopened in the next chunk.
    assert split("はい。<whisper>ここだけ。秘密だよ。</whisper>またね。") == [
        "はい。",
        "<whisper>ここだけ。</whisper>",
        "<whisper>秘密だよ。</whisper>",
        "またね。",
    ]
    assert split("<soft><emphasis>あ。い。</emphasis>う。</soft>え。") == [
        "<soft><emphasis>あ。</emphasis></soft>",
        "<soft><emphasis>い。</emphasis></soft>",
        "<soft>う。</soft>",
        "え。",
    ]
    # An opening tag without its closing tag applies to the rest of the text.
    assert split("<whisper>一つ。二つ。") == [
        "<whisper>一つ。</whisper>",
        "<whisper>二つ。</whisper>",
    ]
    # A stray bracket is ordinary text.
    assert split("一つ[。二つ。") == ["一つ[。", "二つ。"]
    # Tags without text after them stay with the text before them.
    assert split("一つ。二つ。[soft breathy giggle]") == ["一つ。", "二つ。[soft breathy giggle]"]
    # A long scoped passage is still split into chunks.
    long_text = "<whisper>" + "これは長い文章の一文です。" * 100 + "</whisper>"
    chunks = split(long_text, min_chars=80)
    assert len(chunks) == 15
    assert all(c.startswith("<whisper>") and c.endswith("</whisper>") for c in chunks)
    assert "".join(c.removeprefix("<whisper>").removesuffix("</whisper>") for c in chunks) == (
        "これは長い文章の一文です。" * 100
    )


def test_max_seconds_null_selects_the_checkpoint_limit_over_the_server_default(monkeypatch):
    monkeypatch.setattr(main.settings, "default_max_seconds", 10.0)

    response, runtime = _speech(monkeypatch, {"voice": "none"})
    assert runtime.requests[0].max_seconds == 10.0

    response, runtime = _speech(monkeypatch, {"voice": "none", "irodori": {"max_seconds": None}})
    assert response.status_code == 200
    assert runtime.requests[0].max_seconds is None


def test_removed_option_is_rejected_even_when_the_other_spelling_is_null(monkeypatch):
    response, runtime = _speech(
        monkeypatch, {"voice": "none", "caption": "明るい声", "irodori": {"caption": None}}
    )

    assert response.status_code == 400
    assert runtime.requests == []


def test_voice_alias_with_no_ref_and_a_reference_is_rejected(tmp_path, monkeypatch):
    (tmp_path / "speaker.wav").write_bytes(b"fake")
    (tmp_path / "voices.json").write_text(
        json.dumps({"mixed": {"no_ref": True, "ref_wav": "speaker.wav"}}), encoding="utf-8"
    )
    monkeypatch.setattr(main, "voice_registry", VoiceRegistry(main.settings))

    response, runtime = _speech(monkeypatch, {"voice": "mixed"})

    assert response.status_code == 400
    assert "no_ref" in response.json()["error"]["message"]
    assert runtime.requests == []


def test_chunking_does_not_count_tags_as_length():
    # Six spoken characters per sentence: the tags must not make the first chunk long enough.
    text = "[soft breathy giggle]こんにちは。<emphasis>元気</emphasis>ですか。"

    assert main._split_text_for_speech(text, min_chars=7) == [text]
    assert len(main._split_text_for_speech(text, min_chars=6)) == 2


def test_speech_uses_uploaded_voice_and_returns_headers(tmp_path, monkeypatch):
    (tmp_path / "speaker.wav").write_bytes(b"fake")
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    monkeypatch.setattr(main, "voice_registry", VoiceRegistry(main.settings))

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "speaker",
            "response_format": "wav",
        },
    )

    assert response.status_code == 200
    assert response.headers["x-irodori-seed"] == "123"
    assert response.headers["x-irodori-total-to-decode"] == "0.100000"
    assert response.content.startswith(b"RIFF")
    assert runtime.texts == ["こんにちは。"]


def test_speech_passes_lora_adapter_option(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "irodori": {"lora_adapter": "/models/adapters/speaker-a"},
        },
    )

    assert response.status_code == 200
    assert runtime.requests[0].lora_adapter == "/models/adapters/speaker-a"


@pytest.mark.parametrize(
    ("field", "paths"),
    [
        ("ref_wavs", ["/voices/clip-1.wav", "/voices/clip-2.wav"]),
        ("ref_latents", ["/voices/clip-1.pt", "/voices/clip-2.pt"]),
    ],
)
def test_speech_passes_multiple_reference_options(monkeypatch, field, paths):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "irodori": {field: paths},
        },
    )

    assert response.status_code == 200
    assert getattr(runtime.requests[0], field) == paths
    assert runtime.requests[0].max_ref_seconds is None


@pytest.mark.parametrize("value", [[], [""], "clip.wav"])
def test_speech_rejects_invalid_multiple_reference_options(monkeypatch, value):
    runtime = FakeRuntime()
    manager = FakeRuntimeManager(runtime=runtime)
    monkeypatch.setattr(main, "runtime_manager", manager)

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "ref_wavs": value,
        },
    )

    assert response.status_code in {400, 422}
    assert manager.thread_ids == []
    assert runtime.requests == []


@pytest.mark.parametrize(
    "irodori",
    [
        {"ref_wav": "/voices/one.wav", "ref_wavs": ["/voices/two.wav"]},
        {"ref_latent": "/voices/one.pt", "ref_latents": ["/voices/two.pt"]},
        {"ref_wavs": ["/voices/one.wav"], "ref_latents": ["/voices/one.pt"]},
        {"no_ref": True, "ref_wavs": ["/voices/one.wav"]},
        {"ref_embed": "/voices/speaker.safetensors", "ref_wavs": ["/voices/one.wav"]},
    ],
)
def test_speech_rejects_conflicting_reference_options_before_loading_runtime(monkeypatch, irodori):
    runtime = FakeRuntime()
    manager = FakeRuntimeManager(runtime=runtime)
    monkeypatch.setattr(main, "runtime_manager", manager)

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "irodori": irodori,
        },
    )

    assert response.status_code == 400
    assert manager.thread_ids == []
    assert runtime.requests == []


def test_speech_runs_model_load_and_synthesis_in_executor(monkeypatch):
    runtime = FakeRuntime()
    manager = FakeRuntimeManager(runtime=runtime)
    monkeypatch.setattr(main, "runtime_manager", manager)
    caller_thread = threading.get_ident()

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "response_format": "wav",
        },
    )

    assert response.status_code == 200
    assert manager.thread_ids
    assert runtime.thread_ids
    assert caller_thread not in manager.thread_ids
    assert caller_thread not in runtime.thread_ids


def test_speech_returns_503_when_synthesis_queue_times_out(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    monkeypatch.setattr(main.settings, "synthesis_wait_timeout", 0.01)
    monkeypatch.setattr(main.settings, "max_concurrent_synthesis", 1)
    monkeypatch.setattr(main, "_synthesis_semaphore", NeverAvailableSemaphore())
    monkeypatch.setattr(main, "_synthesis_semaphore_limit", 1)

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "response_format": "wav",
        },
    )

    assert response.status_code == 503
    assert "Synthesis queue is full" in response.json()["error"]["message"]
    assert runtime.texts == []


def test_speech_returns_503_when_batch_queue_times_out(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    monkeypatch.setattr(main.settings, "max_batch_size", 4)
    monkeypatch.setattr(main.settings, "synthesis_wait_timeout", 0.0)

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={"model": "irodori-tts", "input": "こんにちは。", "voice": "none"},
    )

    assert response.status_code == 503
    assert response.json()["error"]["message"] == (
        "Synthesis queue is full. Retry after a moment. timeout=0.0s"
    )
    assert runtime.texts == []


def test_speech_batch_mode_serves_requests_on_separate_event_loops(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    monkeypatch.setattr(main.settings, "max_batch_size", 4)
    monkeypatch.setattr(main.settings, "synthesis_wait_timeout", 1.0)
    client = TestClient(main.app)
    body = {"model": "irodori-tts", "input": "こんにちは。", "voice": "none"}

    # Without a context manager, TestClient runs each request on a new event loop.
    first = client.post("/v1/audio/speech", json=body)
    second = client.post("/v1/audio/speech", json=body)

    assert (first.status_code, second.status_code) == (200, 200)


def test_speech_stream_format_sse_returns_queue_timeout_as_error_event(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    monkeypatch.setattr(main.settings, "synthesis_wait_timeout", 0.01)
    monkeypatch.setattr(main.settings, "max_concurrent_synthesis", 1)
    monkeypatch.setattr(main, "_synthesis_semaphore", NeverAvailableSemaphore())
    monkeypatch.setattr(main, "_synthesis_semaphore_limit", 1)

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "response_format": "wav",
            "stream_format": "sse",
        },
    )

    assert response.status_code == 200
    assert sse_events(response.text) == [
        (
            "error",
            {
                "error": {
                    "message": "Synthesis queue is full. Retry after a moment. timeout=0.0s",
                    "type": "server_error",
                    "param": None,
                    "code": "synthesis_queue_timeout",
                }
            },
        )
    ]
    assert runtime.texts == []


def test_speech_stream_format_sse_returns_runtime_error_event(monkeypatch):
    runtime = FakeRuntime(exc=ValueError("runtime validation failed"))
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "response_format": "wav",
            "stream_format": "sse",
        },
    )

    assert response.status_code == 200
    assert sse_events(response.text) == [
        (
            "error",
            {
                "error": {
                    "message": "runtime validation failed",
                    "type": "invalid_request_error",
                    "param": None,
                    "code": "invalid_request",
                }
            },
        )
    ]


def test_speech_stream_format_sse_releases_slot_before_yielding_chunk(monkeypatch):
    semaphore = RecordingSemaphore()
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))

    async def fake_acquire_synthesis_slot():
        await semaphore.acquire()
        return semaphore

    monkeypatch.setattr(main, "_acquire_synthesis_slot", fake_acquire_synthesis_slot)

    async def run_test():
        response = main._stream_speech_response(
            main.SamplingRequest(text="こんにちは。"),
            ["こんにちは。"],
            "wav",
            0.0,
        )
        chunk = await response.body_iterator.__anext__()
        assert chunk.startswith("event: audio_chunk\n")
        assert semaphore.released is True

    asyncio.run(run_test())


def test_speech_stream_format_sse_holds_slot_until_cancelled_synthesis_finishes(monkeypatch):
    semaphore = RecordingSemaphore()

    async def run_test():
        started = asyncio.Event()
        release_synthesis = asyncio.Event()
        main_thread_loop = asyncio.get_running_loop()

        class SlowRuntime:
            def synthesize(self, req, *, log_fn=None):
                main_thread_loop.call_soon_threadsafe(started.set)
                asyncio.run_coroutine_threadsafe(
                    release_synthesis.wait(), main_thread_loop
                ).result()
                audio = torch.zeros(1, max(1, len(req.text)) * 10)
                return SamplingResult(
                    audio=audio,
                    audios=[audio],
                    sample_rate=1000,
                    stage_timings=[],
                    total_to_decode=0.1,
                    used_seed=123,
                    messages=[],
                )

        monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=SlowRuntime()))

        response = main._stream_speech_response(
            main.SamplingRequest(text="こんにちは。"),
            ["こんにちは。"],
            "wav",
            0.0,
        )
        stream = response.body_iterator
        task = asyncio.create_task(stream.__anext__())

        await asyncio.wait_for(started.wait(), timeout=1)
        task.cancel()
        await asyncio.sleep(0)
        assert semaphore.released is False

        release_synthesis.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert semaphore.released is True

    async def fake_acquire_synthesis_slot():
        await semaphore.acquire()
        return semaphore

    monkeypatch.setattr(main, "_acquire_synthesis_slot", fake_acquire_synthesis_slot)

    asyncio.run(run_test())


def test_speech_chunking_can_be_disabled_per_request(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    text = (
        "これは短い文です。これはまだ同じチャンクに残る文です。"
        "ここまでで十分長くなったので分割されます。最後です。"
    )

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": text,
            "voice": "none",
            "response_format": "wav",
            "irodori": {
                "chunking_enabled": False,
            },
        },
    )

    assert response.status_code == 200
    assert runtime.texts == [text]


def test_speech_chunking_splits_only_after_min_chars(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    text = (
        "これは短い文です。これはまだ同じチャンクに残る文です。"
        "ここまでで十分長くなったので分割されます。最後です。"
    )

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": text,
            "voice": "none",
            "response_format": "wav",
            "irodori": {
                "chunking_enabled": True,
                "chunk_min_chars": 35,
            },
        },
    )

    assert response.status_code == 200
    assert len(runtime.texts) == 2
    assert runtime.texts[0].endswith("。")
    assert runtime.texts[1] == "最後です。"
    assert runtime.batch_sizes == []


def test_speech_batches_chunks_when_batching_is_enabled(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=main.logger.name)
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    monkeypatch.setattr(main.settings, "max_batch_size", 4)

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "一つ目です。二つ目の文です。三つ目の長い文です。",
            "voice": "none",
            "response_format": "pcm",
            "irodori": {"chunking_enabled": True, "chunk_min_chars": 1},
        },
    )

    assert response.status_code == 200
    assert runtime.texts == ["一つ目です。", "二つ目の文です。", "三つ目の長い文です。"]
    assert runtime.batch_sizes == [3]
    assert len(response.content) == 2 * (6 + 8 + 10) * 10
    assert [m for m in caplog.messages if m.startswith("speech chunk ")] == [
        "speech chunk 1/3 started: chars=6",
        "speech chunk 2/3 started: chars=8",
        "speech chunk 3/3 started: chars=10",
        "speech chunk 1/3 completed: audio_seconds=0.06",
        "speech chunk 2/3 completed: audio_seconds=0.08",
        "speech chunk 3/3 completed: audio_seconds=0.10",
    ]


def test_speech_chunking_uses_first_sentence_min_chars_only_for_first_split(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    monkeypatch.setattr(main.settings, "default_first_sentence_chunk_min_chars", 10)

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "最初は速く、すぐ返します。次は長くて、通常のままです。",
            "voice": "none",
            "response_format": "wav",
            "irodori": {
                "chunking_enabled": True,
                "chunk_min_chars": 80,
                "first_sentence_chunk_min_chars": 1,
            },
        },
    )

    assert response.status_code == 200
    assert runtime.texts == [
        "最初は速く、",
        "すぐ返します。次は長くて、通常のままです。",
    ]


def test_speech_chunking_uses_default_first_sentence_min_chars(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    monkeypatch.setattr(main.settings, "default_first_sentence_chunk_min_chars", 1)

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "最初は速く、すぐ返します。次は長くて、通常のままです。",
            "voice": "none",
            "response_format": "wav",
            "irodori": {
                "chunking_enabled": True,
                "chunk_min_chars": 80,
            },
        },
    )

    assert response.status_code == 200
    assert runtime.texts == [
        "最初は速く、",
        "すぐ返します。次は長くて、通常のままです。",
    ]


def test_speech_chunking_explicit_null_disables_default_first_sentence_min_chars(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    monkeypatch.setattr(main.settings, "default_first_sentence_chunk_min_chars", 1)

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "最初は速く、すぐ返します。次は長くて、通常のままです。",
            "voice": "none",
            "response_format": "wav",
            "irodori": {
                "chunking_enabled": True,
                "chunk_min_chars": 80,
                "first_sentence_chunk_min_chars": None,
            },
        },
    )

    assert response.status_code == 200
    assert runtime.texts == ["最初は速く、すぐ返します。次は長くて、通常のままです。"]


def test_speech_chunking_does_not_split_shorter_first_sentence(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "短い。これは続きです。",
            "voice": "none",
            "response_format": "wav",
            "irodori": {
                "chunking_enabled": True,
                "chunk_min_chars": 80,
                "first_sentence_chunk_min_chars": 10,
            },
        },
    )

    assert response.status_code == 200
    assert runtime.texts == ["短い。これは続きです。"]


def test_speech_stream_format_sse_emits_each_chunk(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    text = (
        "これは短い文です。これはまだ同じチャンクに残る文です。"
        "ここまでで十分長くなったので分割されます。最後です。"
    )

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": text,
            "voice": "none",
            "response_format": "wav",
            "stream_format": "sse",
            "irodori": {
                "chunking_enabled": True,
                "chunk_min_chars": 35,
            },
        },
    )

    assert response.status_code == 200
    assert len(runtime.texts) == 2
    events = sse_events(response.text)
    assert [event for event, _data in events] == ["audio_chunk", "audio_chunk", "done"]
    assert [data["text"] for _event, data in events[:2]] == runtime.texts
    assert events[0][1]["index"] == 0
    assert events[1][1]["index"] == 1
    assert events[2][1] == {"chunks": 2}


def test_speech_stream_format_sse_in_batch_mode_emits_each_chunk(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    monkeypatch.setattr(main.settings, "max_batch_size", 4)

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "一つ目です。二つ目の文です。",
            "voice": "none",
            "stream_format": "sse",
            "irodori": {"chunking_enabled": True, "chunk_min_chars": 1},
        },
    )

    assert response.status_code == 200
    events = sse_events(response.text)
    assert [event for event, _data in events] == ["audio_chunk", "audio_chunk", "done"]
    assert [data["text"] for _event, data in events[:2]] == ["一つ目です。", "二つ目の文です。"]
    assert events[2][1] == {"chunks": 2}
    assert runtime.batch_sizes == [1, 1]


def test_speech_stream_format_sse_in_batch_mode_returns_runtime_error_event(monkeypatch):
    runtime = FakeRuntime(exc=RuntimeError("boom"))
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    monkeypatch.setattr(main.settings, "max_batch_size", 4)

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "stream_format": "sse",
        },
    )

    assert response.status_code == 200
    assert sse_events(response.text) == [
        (
            "error",
            {
                "error": {
                    "message": "boom",
                    "type": "server_error",
                    "param": None,
                    "code": "stream_error",
                }
            },
        )
    ]


def test_speech_chunking_skips_when_seconds_is_explicit(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    text = (
        "これは短い文です。これはまだ同じチャンクに残る文です。"
        "ここまでで十分長くなったので分割されます。最後です。"
    )

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": text,
            "voice": "none",
            "response_format": "wav",
            "irodori": {
                "chunking_enabled": True,
                "chunk_min_chars": 35,
                "seconds": 5.0,
            },
        },
    )

    assert response.status_code == 200
    assert runtime.texts == [text]


def test_speech_rejects_invalid_chunk_min_chars(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "response_format": "wav",
            "irodori": {
                "chunking_enabled": True,
                "chunk_min_chars": 0,
            },
        },
    )

    assert response.status_code == 400
    assert "chunk_min_chars" in response.json()["error"]["message"]


@pytest.mark.parametrize("value", [0, -1])
def test_speech_rejects_invalid_first_sentence_chunk_min_chars(monkeypatch, value):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "response_format": "wav",
            "irodori": {
                "chunking_enabled": True,
                "first_sentence_chunk_min_chars": value,
            },
        },
    )

    assert response.status_code == 400
    assert "first_sentence_chunk_min_chars" in response.json()["error"]["message"]
    assert runtime.texts == []


@pytest.mark.parametrize(
    ("interval", "expected"),
    [
        (0, [False] * 5),
        (1, [True] * 5),
        (3, [False, False, True, False, False]),
    ],
)
def test_empty_cache_due_follows_configured_interval(monkeypatch, interval, expected):
    monkeypatch.setattr(main.settings, "empty_cache_interval", interval)
    monkeypatch.setattr(main, "_synthesis_since_empty_cache", 0)

    assert [main._empty_cache_due() for _ in range(5)] == expected


def test_empty_cache_due_counts_failed_syntheses(monkeypatch):
    runtime = FakeRuntime(exc=RuntimeError("boom"))
    monkeypatch.setattr(main.settings, "empty_cache_interval", 2)
    monkeypatch.setattr(main, "_synthesis_since_empty_cache", 0)
    released: list[object] = []
    monkeypatch.setattr(main, "_release_device_cache", released.append)
    request = main._build_sampling_request(
        main.SpeechRequest(model="irodori-tts", input="こんにちは。", voice="none"),
        main.VoiceSpec(voice_id="none", no_ref=True),
    )

    for _ in range(2):
        with pytest.raises(RuntimeError):
            main._synthesize_once(runtime, request)

    assert released == [runtime]


def test_openai_speed_maps_to_inverse_duration_scale():
    payload = main.SpeechRequest(
        model="irodori-tts",
        input="こんにちは。",
        voice="none",
        speed=1.25,
    )
    voice = main.VoiceSpec(voice_id="none", no_ref=True)

    request = main._build_sampling_request(payload, voice)

    assert request.duration_scale == 0.8
