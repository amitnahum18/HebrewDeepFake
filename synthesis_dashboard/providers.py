import base64
import hashlib
import json
import math
import time
import wave
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING
from pathlib import Path
from typing import Any

import av
import numpy as np
from openai import APIError, OpenAI
from websockets.sync.client import connect

from openrouter_client import OpenRouterError, make_client, request_speech


INSTRUCTIONS = "Read the supplied Hebrew text verbatim. Do not add introductions, translate, or paraphrase."
AUDIO_TOKEN_CAP = 768
MAX_AUDIO_BYTES = 12 * 1024 * 1024


@dataclass(frozen=True)
class Model:
    label: str
    route: str
    format: str
    rate: Decimal
    sunset: str = ""

    @property
    def key_name(self):
        return "OPENROUTER_API_KEY" if self.route == "OpenRouter" else "OPENAI_API_KEY"


MODELS = {
    "google/gemini-3.8-flash-lite-tts": Model("Gemini 3.8 Flash-Lite TTS", "OpenRouter", "pcm", Decimal(6)),
    "google/gemini-3.8-flash-tts": Model("Gemini 3.8 Flash TTS", "OpenRouter", "pcm", Decimal(9)),
    "elevenlabs/eleven-v3": Model("Eleven v3", "OpenRouter", "mp3", Decimal(80)),
    "elevenlabs/eleven-v3-conversational": Model("Eleven v3 Conversational", "OpenRouter", "mp3", Decimal(40)),
    "elevenlabs/eleven-v4": Model("Eleven v4", "OpenRouter", "mp3", Decimal(80)),
    "openai/gpt-4o-mini-tts": Model("GPT-4o mini TTS", "OpenAI Speech API", "wav", Decimal(12), "2027-01-06"),
    "openai/tts-1": Model("TTS-1", "OpenAI Speech API", "wav", Decimal(15), "2027-01-06"),
    "openai/gpt-realtime-mini": Model("GPT Realtime mini", "OpenAI Realtime", "pcm", Decimal(0), "2027-01-20"),
}


class GenerationError(Exception):
    pass


def ceil(value):
    return int(Decimal(value).to_integral_value(rounding=ROUND_CEILING))


def token_allowance(text):
    return len(text.encode("utf-8")) + 256


def estimated_micros(row, duration, realtime_rate):
    slug, text = row["planned_model"], row["transcript_he"]
    model = MODELS[slug]
    if slug.startswith("elevenlabs/") or slug == "openai/tts-1":
        return ceil(len(text) * model.rate)
    if model.route == "OpenAI Realtime":
        return ceil(token_allowance(text) * Decimal("0.60") + math.ceil(duration * 20) * realtime_rate)
    if model.route == "OpenRouter":
        return ceil(token_allowance(text) * Decimal("0.50") + math.ceil(duration * 25) * model.rate)
    return ceil(token_allowance(text) * Decimal("0.60") + math.ceil(duration * 25) * model.rate)


def reserve_micros(row, realtime_rate):
    slug, text = row["planned_model"], row["transcript_he"]
    model = MODELS[slug]
    if slug.startswith("elevenlabs/") or slug == "openai/tts-1":
        return ceil(len(text) * model.rate * Decimal("1.15"))
    if model.route == "OpenAI Realtime":
        return ceil(token_allowance(text) * Decimal("0.60") + AUDIO_TOKEN_CAP * max(realtime_rate, Decimal("2.40")))
    if model.route == "OpenRouter":
        return ceil(token_allowance(text) * Decimal("0.50") + AUDIO_TOKEN_CAP * model.rate * 2)
    # The Speech API has no per-request output-token cap. Keep a conservative
    # USD 0.10 hold until reconciled against the provider's billing.
    return 100_000


def openrouter_usage(key, generation_id, timeout=8):
    if not generation_id:
        return {}
    try:
        with make_client(api_key=key, timeout=timeout) as client:
            data = client.get("/generation", cast_to=dict[str, Any],
                              options={"params": {"id": generation_id}}).get("data", {})
    except APIError:
        return {}
    cost = data.get("total_cost")
    try:
        reported = None if cost is None else ceil(Decimal(str(cost)) * 1_000_000)
    except (ArithmeticError, ValueError):
        return {}
    if reported is not None and reported < 0:
        return {}
    return {
        "reported": reported,
        "served_model": data.get("model"),
        "input_tokens": data.get("native_tokens_prompt"),
        "output_tokens": data.get("native_tokens_completion"),
        "billing_basis": "openrouter_reported" if reported is not None else "pending_provider",
    }


def read_chunks(chunks):
    payload = bytearray()
    for part in chunks:
        payload.extend(part)
        if len(payload) > MAX_AUDIO_BYTES:
            raise GenerationError("Provider audio exceeded the response size limit.")
    if not payload:
        raise GenerationError("The provider returned no audio.")
    return bytes(payload)


def realtime(row, key, rate, path):
    model = row["planned_model"].split("/", 1)[1]
    voice = row["proposed_voice_selector"]
    response = None
    deadline = time.monotonic() + 65
    with connect(f"wss://api.openai.com/v1/realtime?model={model}",
                 additional_headers={"Authorization": f"Bearer {key}"}, open_timeout=12,
                 close_timeout=3, max_size=2 * 1024 * 1024) as ws:
        # Wait for the configured session before asking for a single response.
        if json.loads(ws.recv(timeout=12)).get("type") != "session.created":
            raise GenerationError("Realtime did not create a session.")
        ws.send(json.dumps({"type": "session.update", "session": {
            "type": "realtime", "instructions": INSTRUCTIONS, "output_modalities": ["audio"],
            "max_output_tokens": AUDIO_TOKEN_CAP,
            "audio": {"input": {"turn_detection": None},
                      "output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": voice}},
        }}))
        while True:
            event = json.loads(ws.recv(timeout=max(0, deadline - time.monotonic())))
            if event.get("type") == "error":
                raise GenerationError("Realtime rejected the session configuration.")
            if event.get("type") == "session.updated":
                if event["session"].get("audio", {}).get("output", {}).get("voice") != voice:
                    raise GenerationError("Realtime did not confirm the requested voice.")
                if event["session"].get("model") != model:
                    served = event["session"].get("model") or ""
                    if not served.startswith(model + "-"):
                        raise GenerationError("Realtime returned an unexpected model.")
                served = event["session"].get("model")
                break
        ws.send(json.dumps({"type": "conversation.item.create", "item": {
            "type": "message", "role": "user", "content": [{"type": "input_text", "text": row["transcript_he"]}],
        }}))
        ws.send(json.dumps({"type": "response.create"}))

        def parts():
            nonlocal response
            while True:
                event = json.loads(ws.recv(timeout=max(0, deadline - time.monotonic())))
                event_type = event.get("type")
                if event_type in {"response.output_audio.delta", "response.audio.delta"}:
                    yield base64.b64decode(event["delta"], validate=True)
                elif event_type == "response.done":
                    response = event["response"]
                    return
                elif event_type == "error":
                    raise GenerationError("Realtime returned an error while generating audio.")

        # Let final usage survive failed/incomplete generations that returned no audio.
        try:
            audio = read_chunks(parts())
        except GenerationError:
            if response is None:
                raise
            audio = b""
    usage = response.get("usage") or {}
    input_tokens, output_tokens = usage.get("input_tokens"), usage.get("output_tokens")
    audio_tokens = (usage.get("output_token_details") or {}).get("audio_tokens")
    measured = None
    if all(isinstance(n, int) and n >= 0 for n in (input_tokens, output_tokens, audio_tokens)) and audio_tokens <= output_tokens:
        measured = ceil(Decimal("0.60") * input_tokens + rate * audio_tokens
                        + Decimal("2.40") * (output_tokens - audio_tokens))
    if audio:
        path.write_bytes(audio)
    return {
        "request_id": response.get("id"), "served_model": served,
        "input_tokens": input_tokens, "output_tokens": output_tokens, "audio_tokens": audio_tokens,
        "measured": measured, "billing_basis": "realtime_usage" if measured is not None else "pending_provider",
        "error": None if audio and response.get("status") == "completed" else "Realtime output was incomplete.",
    }


def synthesize(row, key, rate, path):
    slug = row["planned_model"]
    spec = MODELS[slug]
    if spec.route == "OpenAI Realtime":
        return realtime(row, key, rate, path)
    if spec.route == "OpenRouter":
        google = slug.startswith("google/")
        options = {"provider": {"allow_fallbacks": False, "options": {
            "google-ai-studio": {"maxOutputTokens": AUDIO_TOKEN_CAP}} if google else
            {"elevenlabs": {"language_code": "he"}}}}
        if google:
            options["instructions"] = INSTRUCTIONS
        try:
            result = request_speech(row["transcript_he"], model=slug, voice=row["proposed_voice_selector"],
                                    output=path, response_format=spec.format, extra_body=options, api_key=key)
        except OpenRouterError as error:
            raise GenerationError(str(error)) from None
        generation_id = result.get("generation_id")
        billing = {}
        for delay in (0, 1, 2):
            if not generation_id:
                break
            time.sleep(delay)
            billing = openrouter_usage(key, generation_id)
            if billing.get("reported") is not None:
                break
        return {"request_id": generation_id, **billing}
    model = slug.split("/", 1)[1]
    options = {"instructions": INSTRUCTIONS} if model == "gpt-4o-mini-tts" else {}
    try:
        with OpenAI(api_key=key, timeout=65, max_retries=0) as client:
            with client.audio.speech.with_streaming_response.create(
                model=model, voice=row["proposed_voice_selector"], input=row["transcript_he"],
                response_format="wav", **options
            ) as response:
                content_type = response.headers.get("content-type", "")
                if not content_type.startswith(("audio/", "application/octet-stream")):
                    raise GenerationError("OpenAI Speech returned a non-audio response.")
                audio = read_chunks(response.iter_bytes())
                request_id = response.headers.get("x-request-id")
                served = response.headers.get("openai-model")
        path.write_bytes(audio)
    except APIError as error:
        status = getattr(error, "status_code", None)
        raise GenerationError(f"OpenAI Speech HTTP {status}." if status else "OpenAI Speech connection failed.") from None
    return {"request_id": request_id, "served_model": served, "billing_basis": "speech_estimate"}


def normalize_audio(raw: Path, output: Path):
    """Decode provider audio to the pilot format with lightweight signal checks."""
    with av.open(str(raw), **({"format": "s16le", "options": {"sample_rate": "24000", "ch_layout": "mono"}}
                             if raw.suffix == ".pcm" else {})) as source:
        stream = source.streams.audio[0]
        converter = av.AudioResampler(format="s16", layout="mono", rate=16000)
        chunks = [part.to_ndarray().ravel() for frame in source.decode(stream) for part in converter.resample(frame)]
        chunks.extend(part.to_ndarray().ravel() for part in converter.resample(None))
    if not chunks:
        raise GenerationError("Audio did not contain decodable samples.")
    samples = np.concatenate(chunks).astype("<i2")
    seconds = len(samples) / 16000
    rms = float(np.sqrt(np.mean((samples.astype(float) / 32768) ** 2)))
    if not 0.25 <= seconds <= 60 or rms < 0.0001:
        raise GenerationError("Audio was silent or outside the technical duration range.")
    pcm = samples.tobytes()
    with wave.open(str(output), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    return {
        "duration_s": round(seconds, 5), "pcm_sha256": hashlib.sha256(pcm).hexdigest(),
        "wav_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "raw_sha256": hashlib.sha256(raw.read_bytes()).hexdigest(), "rms": round(rms, 7),
        "sample_rate_hz": 16000, "recorded_utc": datetime.now(timezone.utc).isoformat(),
    }
