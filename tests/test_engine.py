"""Regras do motor que não dependem de carregar um modelo."""

import shutil
import wave

import numpy as np
import pytest

from transcritor import audio as audio_mod
from transcritor.postprocess import Segment
from transcritor.engine import Clip, Options, Transcriber, _Progress, merge_regions, pad_regions


def test_merge_regions_respects_window_and_gaps():
    regions = [(0.0, 5.0), (5.5, 12.0), (12.2, 28.0), (28.5, 40.0), (50.0, 52.0)]
    clips = merge_regions(regions, max_len=29.5, max_gap=3.0)
    assert [(c.start, c.end) for c in clips] == [(0.0, 28.0), (28.5, 40.0), (50.0, 52.0)]
    assert all(c.duration <= 29.5 for c in clips)


def test_merge_regions_splits_overlong_region():
    clips = merge_regions([(0.0, 70.0)], max_len=29.5)
    assert all(c.duration <= 29.5 for c in clips)
    assert clips[0].start == 0.0 and clips[-1].end == 70.0


def test_pad_regions_never_crosses_half_of_the_gap():
    padded = pad_regions([(1.0, 2.0), (2.4, 3.0), (10.0, 11.0)], pad=0.3, duration=11.1)
    assert padded == [(0.7, 2.2), (2.2, 3.3), (9.7, 11.1)]


def test_progress_is_weighted_by_duration():
    seen = []
    tracker = _Progress([Clip(0, 10), Clip(10, 40)], seen.append)
    tracker.complete([0])
    tracker.complete([0, 1])
    assert seen == [0.0, 0.25, 1.0]


def _gpu_transcriber(device_opt="auto"):
    t = Transcriber(Options(device=device_opt, batch_size=8), notify=lambda m: None)
    t.device = "cuda"
    return t


def test_recover_halves_batch_on_oom():
    t = _gpu_transcriber()
    assert t._recover(RuntimeError("CUDA failed with error out of memory"))
    assert t.batch_size == 4


def test_recover_falls_back_to_cpu_on_cuda_error(monkeypatch):
    t = _gpu_transcriber()
    loaded = []
    monkeypatch.setattr(t, "_load", lambda device: loaded.append(device))
    assert t._recover(RuntimeError("Library cublas64_12.dll is not found or cannot be loaded"))
    assert loaded == ["cpu"]


def test_recover_respects_forced_cuda():
    t = _gpu_transcriber("cuda")
    t.batch_size = 1
    assert not t._recover(RuntimeError("CUDA error: an illegal memory access"))


def _write_tone(path, seconds=1.0, rate=44100):
    t = np.linspace(0, seconds, int(rate * seconds), endpoint=False)
    samples = (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype("<i2")
    stereo = np.repeat(samples[:, None], 2, axis=1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(stereo.tobytes())


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg não instalado")
def test_load_audio_ffmpeg_and_pyav_agree(tmp_path, monkeypatch):
    path = tmp_path / "tom.wav"
    _write_tone(path)
    via_ffmpeg = audio_mod.load_audio(path)
    monkeypatch.setattr(audio_mod, "ffmpeg_path", lambda: None)
    via_pyav = audio_mod.load_audio(path)
    assert via_ffmpeg.dtype == np.float32
    assert abs(len(via_ffmpeg) - 16000) < 400 and abs(len(via_pyav) - 16000) < 400
    # o downmix estéreo->mono pode somar os canais (-3 dB); o Whisper normaliza o volume
    assert 0.2 < np.abs(via_ffmpeg).max() < 0.5 and 0.2 < np.abs(via_pyav).max() < 0.5


def test_load_audio_rejects_garbage(tmp_path):
    bad = tmp_path / "ruim.mp3"
    bad.write_bytes(b"isto nao e audio")
    with pytest.raises(audio_mod.AudioError):
        audio_mod.load_audio(bad)


class _FwSeg:
    def __init__(self, text, start, end):
        self.text, self.start, self.end, self.seek = text, start, end, 0
        self.words, self.avg_logprob, self.no_speech_prob = [], -0.2, 0.01


def test_check_clip_redoes_clip_that_lost_most_of_its_speech(monkeypatch):
    t = Transcriber(Options(), notify=lambda m: None)
    clips = [Clip(0.3, 28.8, language="pt")]
    full = [Segment(0.3, 25.0, "Trata-se, na verdade, de uma obra difusa " * 5, language="pt")]
    monkeypatch.setattr(t, "_decode_sequential", lambda audio, clips, idx, lang, tracker: {0: full})
    out = t._check_clip(None, clips, 0, [_FwSeg("Agora uma parte curta em inglês.", 25.5, 28.2)])
    assert out == full


def test_check_clip_keeps_batched_text_when_redo_is_not_longer(monkeypatch):
    t = Transcriber(Options(), notify=lambda m: None)
    clips = [Clip(0.0, 20.0, language="pt")]
    monkeypatch.setattr(t, "_decode_sequential", lambda audio, clips, idx, lang, tracker: {0: []})
    out = t._check_clip(None, clips, 0, [_FwSeg("Sim.", 1.0, 1.5)])
    assert [s.text for s in out] == ["Sim."]


def test_check_clip_skips_coverage_check_without_vad(monkeypatch):
    t = Transcriber(Options(vad=False), notify=lambda m: None)
    clips = [Clip(0.0, 15.0, language="en")]
    invented = [Segment(2.0, 4.0, "So, let's get started. " * 3, language="en")]
    monkeypatch.setattr(t, "_decode_sequential", lambda audio, clips, idx, lang, tracker: {0: invented})
    out = t._check_clip(None, clips, 0, [_FwSeg("So,", 1.0, 1.5)])
    assert [s.text for s in out] == ["So,"]
