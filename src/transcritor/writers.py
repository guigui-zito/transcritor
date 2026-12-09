"""Geração dos arquivos de saída (txt, srt, vtt, json, tsv) com escrita atômica."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .postprocess import Segment, build_cues, paragraphs

FORMATS = ("txt", "srt", "vtt", "json", "tsv")


def _timestamp(seconds: float, sep: str) -> str:
    ms = max(0, int(round(seconds * 1000)))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def render_txt(segments: list[Segment]) -> str:
    return "\n\n".join(paragraphs(segments)) + "\n" if segments else ""


def render_srt(segments: list[Segment]) -> str:
    blocks = [
        f"{i}\n{_timestamp(c.start, ',')} --> {_timestamp(c.end, ',')}\n{c.text}\n"
        for i, c in enumerate(build_cues(segments), 1)
    ]
    return "\n".join(blocks)


def render_vtt(segments: list[Segment]) -> str:
    blocks = [f"{_timestamp(c.start, '.')} --> {_timestamp(c.end, '.')}\n{c.text}\n" for c in build_cues(segments)]
    return "WEBVTT\n\n" + "\n".join(blocks)


def render_tsv(segments: list[Segment]) -> str:
    lines = ["start\tend\ttext"]
    for s in segments:
        text = s.text.replace("\t", " ").replace("\n", " ")
        lines.append(f"{int(round(s.start * 1000))}\t{int(round(s.end * 1000))}\t{text}")
    return "\n".join(lines) + "\n"


def render_json(segments: list[Segment], metadata: dict[str, Any]) -> str:
    """Estrutura compatível com o JSON do Whisper (text/segments/words) + metadados."""
    data = {
        "text": " ".join(s.text for s in segments),
        "language": metadata.get("language"),
        "segments": [
            {
                "id": i,
                "start": round(s.start, 3),
                "end": round(s.end, 3),
                "text": s.text,
                "language": s.language,
                "words": [
                    {"start": round(w.start, 3), "end": round(w.end, 3), "word": w.text,
                     "probability": round(w.probability, 4)}
                    for w in s.words
                ],
            }
            for i, s in enumerate(segments)
        ],
        "metadata": metadata,
    }
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def render(fmt: str, segments: list[Segment], metadata: dict[str, Any]) -> str:
    if fmt == "txt":
        return render_txt(segments)
    if fmt == "srt":
        return render_srt(segments)
    if fmt == "vtt":
        return render_vtt(segments)
    if fmt == "tsv":
        return render_tsv(segments)
    if fmt == "json":
        return render_json(segments, metadata)
    raise ValueError(f"formato desconhecido: {fmt}")


def atomic_write(path: Path, content: str) -> None:
    """Grava em arquivo temporário e renomeia: nunca deixa saída pela metade."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def write_outputs(base: Path, formats: list[str], segments: list[Segment], metadata: dict[str, Any]) -> list[Path]:
    written = []
    for fmt in formats:
        target = base.with_name(f"{base.name}.{fmt}")
        atomic_write(target, render(fmt, segments, metadata))
        written.append(target)
    return written
