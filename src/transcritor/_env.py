"""Preparação do ambiente: precisa rodar ANTES de importar ctranslate2/faster_whisper."""

from __future__ import annotations

import ctypes
import importlib.util
import os
import sys
from pathlib import Path

_cuda_libs_ready = False


def configure_environment() -> None:
    # Ferramenta local: sem telemetria e sem o aviso de symlinks do HF no Windows.
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")


def _nvidia_lib_dirs() -> list[Path]:
    """Pastas com DLLs/SOs dos pacotes pip `nvidia-*` (ex.: nvidia-cublas-cu12)."""
    spec = importlib.util.find_spec("nvidia")
    if spec is None or not spec.submodule_search_locations:
        return []
    sub = "bin" if sys.platform == "win32" else "lib"
    dirs = []
    for root in spec.submodule_search_locations:
        for pkg in sorted(Path(root).iterdir()):
            candidate = pkg / sub
            if candidate.is_dir():
                dirs.append(candidate)
    return dirs


def prepare_cuda_libraries() -> list[str]:
    """Torna o cuBLAS instalado via pip visível para o CTranslate2.

    Retorna os nomes das bibliotecas pré-carregadas (vazio se nada foi encontrado,
    caso em que valem as bibliotecas do CUDA Toolkit do sistema, se houver).
    """
    global _cuda_libs_ready
    if _cuda_libs_ready:
        return []
    _cuda_libs_ready = True

    loaded: list[str] = []
    for lib_dir in _nvidia_lib_dirs():
        if sys.platform == "win32":
            os.add_dll_directory(str(lib_dir))
            os.environ["PATH"] = str(lib_dir) + os.pathsep + os.environ.get("PATH", "")
            patterns = ("cublasLt64_*.dll", "cublas64_*.dll")
        else:
            patterns = ("libcublasLt.so.*", "libcublas.so.*")
        # Pré-carregar pelo caminho completo garante que o CTranslate2 encontre a
        # biblioteca já carregada, independente das regras de busca de DLL.
        for pattern in patterns:
            for lib in sorted(lib_dir.glob(pattern)):
                try:
                    if sys.platform == "win32":
                        ctypes.WinDLL(str(lib))
                    else:
                        ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
                    loaded.append(lib.name)
                except OSError:
                    pass
    return loaded


def force_utf8_console() -> None:
    """O console do Windows usa cp1252 por padrão e quebra com caracteres como '…'."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass
