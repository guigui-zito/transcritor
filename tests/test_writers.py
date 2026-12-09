import json

from transcritor.postprocess import Segment, Word
from transcritor.writers import atomic_write, render, write_outputs

SEGMENTS = [
    Segment(0.5, 2.0, "Olá, tudo bem?", [Word(0.5, 1.0, " Olá,", 0.9), Word(1.1, 2.0, " tudo bem?", 0.8)], "pt"),
    Segment(3661.25, 3663.0, "Good morning.", [Word(3661.25, 3663.0, " Good morning.", 0.99)], "en"),
]


def test_srt_format():
    srt = render("srt", SEGMENTS, {})
    assert srt.startswith("1\n00:00:00,500 --> 00:00:02,000\nOlá, tudo bem?\n")
    assert "2\n01:01:01,250 --> 01:01:03,000\nGood morning.\n" in srt


def test_vtt_format():
    vtt = render("vtt", SEGMENTS, {})
    assert vtt.startswith("WEBVTT\n\n00:00:00.500 --> 00:00:02.000\n")


def test_txt_and_tsv():
    assert render("txt", SEGMENTS, {}) == "Olá, tudo bem?\n\nGood morning.\n"
    tsv = render("tsv", SEGMENTS, {}).splitlines()
    assert tsv[0] == "start\tend\ttext"
    assert tsv[2] == "3661250\t3663000\tGood morning."


def test_json_is_whisper_compatible():
    data = json.loads(render("json", SEGMENTS, {"language": "pt", "model": "x"}))
    assert data["text"] == "Olá, tudo bem? Good morning."
    assert data["segments"][1]["language"] == "en"
    assert data["segments"][0]["words"][0] == {"start": 0.5, "end": 1.0, "word": " Olá,", "probability": 0.9}
    assert data["metadata"]["model"] == "x"


def test_empty_transcription_renders():
    assert render("txt", [], {}) == ""
    assert render("srt", [], {}) == ""


def test_write_outputs_is_atomic(tmp_path):
    base = tmp_path / "sub" / "aula.mp3"
    paths = write_outputs(base, ["txt", "srt"], SEGMENTS, {})
    assert [p.name for p in paths] == ["aula.mp3.txt", "aula.mp3.srt"]
    assert sorted(p.name for p in (tmp_path / "sub").iterdir()) == ["aula.mp3.srt", "aula.mp3.txt"]
    atomic_write(paths[0], "novo")
    assert paths[0].read_text(encoding="utf-8") == "novo"
    assert len(list((tmp_path / "sub").iterdir())) == 2  # nenhum .tmp sobrando
