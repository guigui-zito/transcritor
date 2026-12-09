import os
import time
from pathlib import Path

import pytest

from transcritor.audio import collect_inputs
from transcritor.cli import is_done, main, parse_formats, plan_jobs


def touch(path: Path, content: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_parse_formats():
    assert parse_formats("txt, SRT,.json,txt") == ["txt", "srt", "json"]
    assert parse_formats("todos") == ["txt", "srt", "vtt", "json", "tsv"]
    with pytest.raises(ValueError):
        parse_formats("docx")


def test_collect_inputs(tmp_path):
    touch(tmp_path / "a.mp3")
    touch(tmp_path / "notas.txt")
    touch(tmp_path / "sub" / "b.M4A")
    touch(tmp_path / "estranho.bin")

    files, missing = collect_inputs([str(tmp_path)], recursive=False)
    assert [f.name for f in files] == ["a.mp3"]

    files, _ = collect_inputs([str(tmp_path)], recursive=True)
    assert sorted(f.name for f in files) == ["a.mp3", "b.M4A"]

    # arquivo explícito é aceito mesmo com extensão desconhecida; duplicatas somem
    files, missing = collect_inputs(
        [str(tmp_path / "estranho.bin"), str(tmp_path / "*.mp3"), str(tmp_path / "a.mp3"), "nao-existe.wav"],
        recursive=False,
    )
    assert [f.name for f in files] == ["estranho.bin", "a.mp3"]
    assert missing == ["nao-existe.wav"]


def test_plan_jobs_avoids_name_collisions(tmp_path):
    a, b, c = touch(tmp_path / "aula.mp3"), touch(tmp_path / "aula.mp4"), touch(tmp_path / "outra.wav")
    jobs = plan_jobs([a, b, c], None)
    assert [j.base.name for j in jobs] == ["aula.mp3", "aula.mp4", "outra"]
    jobs = plan_jobs([c], tmp_path / "saida")
    assert jobs[0].base == tmp_path / "saida" / "outra"


def test_is_done_requires_all_formats_newer_than_source(tmp_path):
    src = touch(tmp_path / "x.wav")
    (job,) = plan_jobs([src], None)
    assert not is_done(job, ["txt"])
    out = touch(tmp_path / "x.txt")
    assert is_done(job, ["txt"])
    assert not is_done(job, ["txt", "srt"])
    old = time.time() - 100
    os.utime(out, (old, old))
    assert not is_done(job, ["txt"])  # áudio mais novo que a transcrição


def test_main_usage_errors(tmp_path, capsys):
    assert main([]) == 2
    assert main([str(tmp_path / "nada-aqui.mp3")]) == 2
    with pytest.raises(SystemExit):
        main(["x.mp3", "-f", "doc"])


def test_main_skips_already_transcribed(tmp_path, capsys):
    src = touch(tmp_path / "x.wav")
    touch(tmp_path / "x.txt")
    touch(tmp_path / "x.srt")
    assert main([str(src)]) == 0  # nada a fazer: nem carrega o modelo
    assert "pulado" in capsys.readouterr().out
