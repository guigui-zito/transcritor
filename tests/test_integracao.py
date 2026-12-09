"""Testes ponta a ponta com o modelo real (lentos; opcionais).

Rode com:  TRANSCRITOR_INTEGRACAO=1 uv run pytest tests/test_integracao.py
Modelo:    TRANSCRITOR_MODELO_TESTE (padrão: auto)
"""

import json
import os
import subprocess
import sys
import wave

import numpy as np
import pytest

from transcritor.cli import main

pytestmark = pytest.mark.skipif(
    os.environ.get("TRANSCRITOR_INTEGRACAO") != "1", reason="defina TRANSCRITOR_INTEGRACAO=1"
)
MODEL = os.environ.get("TRANSCRITOR_MODELO_TESTE", "auto")


def _tts_wav(path, text):
    script = (
        "Add-Type -AssemblyName System.Speech;"
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
        f"$s.SetOutputToWaveFile('{path}'); $s.Speak('{text}'); $s.Dispose()"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", script], check=True, timeout=120)


@pytest.mark.skipif(sys.platform != "win32", reason="usa a síntese de voz do Windows")
def test_english_speech_end_to_end(tmp_path):
    wav = tmp_path / "fala.wav"
    _tts_wav(wav, "Good morning everyone. Revenue grew twelve percent compared to last year.")
    assert main([str(wav), "-o", str(tmp_path), "-f", "txt,srt,json", "-m", MODEL, "-q"]) == 0

    text = (tmp_path / "fala.txt").read_text(encoding="utf-8").lower()
    assert "good morning" in text and "revenue" in text
    data = json.loads((tmp_path / "fala.json").read_text(encoding="utf-8"))
    assert data["language"] == "en"
    assert data["segments"] and data["segments"][0]["words"]
    assert (tmp_path / "fala.srt").read_text(encoding="utf-8").startswith("1\n")


def test_noise_produces_no_text(tmp_path):
    rng = np.random.default_rng(0)
    noise = (rng.normal(0, 0.01, 16000 * 15) * 32767).astype("<i2")
    wav = tmp_path / "ruido.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(noise.tobytes())
    for extra in ([], ["--sem-vad"]):
        assert main([str(wav), "-o", str(tmp_path), "-f", "txt", "-m", MODEL, "-q", "--sobrescrever", *extra]) == 0
        assert (tmp_path / "ruido.txt").read_text(encoding="utf-8").strip() == ""
