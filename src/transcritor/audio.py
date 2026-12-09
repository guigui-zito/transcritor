"""Leitura de áudio/vídeo e descoberta de arquivos de entrada."""

from __future__ import annotations

import glob
import shutil
import subprocess
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000

MEDIA_EXTENSIONS = frozenset(
    {
        # áudio
        ".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".oga", ".opus", ".wma",
        ".aif", ".aiff", ".amr", ".3ga", ".caf", ".mka", ".mpga", ".spx", ".weba",
        # vídeo
        ".mp4", ".m4v", ".mkv", ".mov", ".avi", ".webm", ".wmv", ".flv", ".3gp",
        ".mpeg", ".mpg", ".ts", ".mts",
    }
)


class AudioError(RuntimeError):
    pass


def ffmpeg_path() -> str | None:
    return shutil.which("ffmpeg")


def load_audio(path: Path, normalize: bool = False) -> np.ndarray:
    """Decodifica qualquer formato suportado pelo FFmpeg para float32 mono 16 kHz."""
    exe = ffmpeg_path()
    if exe is None:
        if normalize:
            raise AudioError("--normalizar requer o executável ffmpeg no PATH")
        return _load_with_pyav(path)

    cmd = [
        exe, "-nostdin", "-hide_banner", "-loglevel", "error",
        # tolera pacotes corrompidos em vez de abortar a decodificação
        "-err_detect", "ignore_err", "-fflags", "+discardcorrupt",
        "-i", str(path),
        "-map", "0:a:0", "-vn", "-sn", "-dn",
    ]
    if normalize:
        # normalização dinâmica: ajuda em gravações muito baixas ou desequilibradas
        cmd += ["-af", "dynaudnorm=f=250:g=15"]
    cmd += ["-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-acodec", "pcm_f32le", "-"]

    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        msg = proc.stderr.decode("utf-8", errors="replace").strip()
        if "matches no streams" in msg or "Stream map" in msg:
            raise AudioError("o arquivo não contém trilha de áudio")
        if not proc.stdout and proc.returncode == 0:
            raise AudioError("a trilha de áudio está vazia")
        raise AudioError(f"falha ao decodificar com ffmpeg: {msg.splitlines()[-1] if msg else 'erro desconhecido'}")

    audio = np.frombuffer(proc.stdout, dtype=np.float32)
    if not np.isfinite(audio).all():
        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    return audio


def _load_with_pyav(path: Path) -> np.ndarray:
    # Implementação própria: o decode_audio do faster-whisper 1.2 quebra com PyAV >= 15.
    import av

    chunks: list[np.ndarray] = []
    try:
        with av.open(str(path), mode="r") as container:
            if not container.streams.audio:
                raise AudioError("o arquivo não contém trilha de áudio")
            stream = container.streams.audio[0]
            resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
            for frame in container.decode(stream):
                chunks += [out.to_ndarray().reshape(-1) for out in resampler.resample(frame)]
            chunks += [out.to_ndarray().reshape(-1) for out in resampler.resample(None)]
    except AudioError:
        raise
    except Exception as exc:  # PyAV levanta vários tipos diferentes
        raise AudioError(f"falha ao decodificar com PyAV: {exc}") from exc
    if not chunks:
        raise AudioError("a trilha de áudio está vazia")
    return np.concatenate(chunks).astype(np.float32, copy=False)


def collect_inputs(entries: list[str], recursive: bool) -> tuple[list[Path], list[str]]:
    """Expande arquivos, pastas e padrões glob. Retorna (arquivos, entradas sem correspondência)."""
    found: list[Path] = []
    missing: list[str] = []
    seen: set[Path] = set()

    def add(p: Path) -> None:
        key = p.resolve()
        if key not in seen:
            seen.add(key)
            found.append(p)

    for entry in entries:
        path = Path(entry)
        if path.is_file():
            add(path)  # arquivo explícito: aceita qualquer extensão
        elif path.is_dir():
            pattern = "**/*" if recursive else "*"
            for child in sorted(path.glob(pattern)):
                if child.is_file() and child.suffix.lower() in MEDIA_EXTENSIONS:
                    add(child)
        else:
            matches = sorted(glob.glob(entry, recursive=recursive))
            files = [Path(m) for m in matches if Path(m).is_file()]
            if not files:
                missing.append(entry)
            for f in files:
                add(f)
    return found, missing
