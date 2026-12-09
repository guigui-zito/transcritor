"""Interface de linha de comando: `transcrever arquivo.mp3 [mais arquivos/pastas...]`."""

from __future__ import annotations

import argparse
import logging
import os
import platform
import subprocess
import sys
import time
import traceback
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from ._env import configure_environment, force_utf8_console
from .audio import AudioError, collect_inputs, ffmpeg_path
from .writers import FORMATS, write_outputs

EXIT_OK, EXIT_FAILURES, EXIT_USAGE, EXIT_INTERRUPTED = 0, 1, 2, 130


@dataclass
class Job:
    source: Path
    base: Path  # caminho de saída sem extensão


def _fmt_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="transcrever",
        description="Transcrição de áudio/vídeo 100% local (português do Brasil e inglês) com Whisper.",
        epilog=(
            "exemplos:\n"
            "  transcrever reuniao.m4a\n"
            "  transcrever gravacoes/ -r -f txt,srt,json -o transcricoes/\n"
            "  transcrever entrevista.mp3 -i pt --termos \"Kubernetes, Itaú, OKR\"\n"
            "  transcrever aula.mp4 -m large-v3-turbo --dispositivo cpu\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("entradas", nargs="*", help="arquivos, pastas ou padrões (ex.: *.mp3)")

    g = p.add_argument_group("idioma")
    g.add_argument("-i", "--idioma", default="auto",
                   help="auto (padrão: detecta trecho a trecho entre os candidatos, inclusive em áudios "
                        "que alternam PT e EN), pt, en ou outro código do Whisper")
    g.add_argument("--candidatos", default="pt,en",
                   help="idiomas possíveis no modo auto (padrão: pt,en)")

    g = p.add_argument_group("saída")
    g.add_argument("-f", "--formatos", default="txt,srt",
                   help=f"lista separada por vírgula entre {', '.join(FORMATS)} ou 'todos' (padrão: txt,srt)")
    g.add_argument("-o", "--saida", type=Path, help="pasta de saída (padrão: a mesma pasta do áudio)")
    g.add_argument("-r", "--recursivo", action="store_true", help="procura arquivos em subpastas")
    g.add_argument("--sobrescrever", action="store_true",
                   help="refaz arquivos já transcritos (por padrão eles são pulados)")

    _, adjust, env = add_engine_arguments(p)
    adjust.add_argument("--termos",
                        help="nomes e termos técnicos que devem ser reconhecidos (ex.: \"Kubernetes, Ana Luíza\")")
    env.add_argument("--baixar-modelo", action="store_true", help="só baixa/carrega o modelo e sai")
    env.add_argument("--diagnostico", action="store_true", help="mostra informações do ambiente e sai")
    env.add_argument("-q", "--silencioso", action="store_true", help="mostra apenas erros e o resumo")
    env.add_argument("-V", "--versao", action="version", version=f"transcritor {__version__}")
    return p


def add_engine_arguments(p: argparse.ArgumentParser) -> tuple[argparse._ArgumentGroup, ...]:
    """Opções do motor, comuns à linha de comando e ao servidor web."""
    quality = p.add_argument_group("qualidade e desempenho")
    quality.add_argument("-m", "--modelo", default="auto",
                         help="auto (large-v3 na GPU, large-v3-turbo na CPU), large-v3, large-v3-turbo, medium, "
                              "small, base, tiny, uma pasta com modelo CTranslate2 ou um repositório do Hugging Face")
    quality.add_argument("--modo", choices=("lote", "sequencial"), default="lote",
                         help="lote: vários trechos em paralelo, refazendo só os suspeitos (padrão, ~2x mais "
                              "rápido); sequencial: um trecho por vez com fallback de temperatura em todos")
    quality.add_argument("--dispositivo", choices=("auto", "cuda", "cpu"), default="auto")
    quality.add_argument("--precisao", default="auto",
                         help="tipo de computação do CTranslate2: auto, float16, int8_float16, int8, float32")
    quality.add_argument("--lote", type=int, default=8,
                         help="trechos decodificados em paralelo no modo lote (padrão: 8; reduz sozinho se faltar memória)")
    quality.add_argument("--feixe", type=int, default=5, help="beam size (padrão: 5)")
    quality.add_argument("--threads", type=int, default=0, help="threads de CPU (padrão: automático)")

    adjust = p.add_argument_group("ajustes de transcrição")
    adjust.add_argument("--contexto", help="texto de contexto/estilo para orientar o modelo")
    adjust.add_argument("--sem-vad", action="store_true",
                        help="desliga a detecção de voz (use se trechos de fala estiverem sendo ignorados)")
    adjust.add_argument("--vad-limiar", type=float, default=0.5,
                        help="sensibilidade do detector de voz, 0-1 (menor = capta fala mais baixa; padrão: 0.5)")
    adjust.add_argument("--sem-palavras", action="store_true", help="desliga os tempos por palavra (mais rápido)")
    adjust.add_argument("--normalizar", action="store_true", help="normaliza o volume antes (gravações baixas)")

    env = p.add_argument_group("modelos e ambiente")
    env.add_argument("--pasta-modelos", help="onde guardar/procurar os modelos (padrão: cache do Hugging Face)")
    env.add_argument("--offline", action="store_true", help="nunca acessa a internet")
    env.add_argument("-v", "--verbose", action="store_true", help="mostra detalhes de depuração")
    return quality, adjust, env


def engine_kwargs(args: argparse.Namespace) -> dict:
    """Converte as opções de add_engine_arguments em argumentos de engine.Options."""
    return dict(
        model=args.modelo, device=args.dispositivo, compute_type=args.precisao, mode=args.modo,
        batch_size=args.lote, beam_size=args.feixe, word_timestamps=not args.sem_palavras,
        vad=not args.sem_vad, vad_threshold=args.vad_limiar, initial_prompt=args.contexto,
        model_dir=args.pasta_modelos, offline=args.offline, normalize=args.normalizar, cpu_threads=args.threads,
    )


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(format="%(levelname)s %(name)s: %(message)s",
                        level=logging.DEBUG if verbose else logging.WARNING)
    if not verbose:
        logging.getLogger("faster_whisper").setLevel(logging.ERROR)
        logging.getLogger("huggingface_hub").setLevel(logging.ERROR)


def parse_formats(value: str) -> list[str]:
    if value.strip().lower() == "todos":
        return list(FORMATS)
    fmts = [f.strip().lower().lstrip(".") for f in value.split(",") if f.strip()]
    bad = [f for f in fmts if f not in FORMATS]
    if bad or not fmts:
        raise ValueError(f"formato inválido: {', '.join(bad) or value!r} (válidos: {', '.join(FORMATS)}, todos)")
    return list(dict.fromkeys(fmts))


def plan_jobs(files: list[Path], out_dir: Path | None) -> list[Job]:
    jobs = [Job(f, (out_dir or f.parent) / f.stem) for f in files]
    # "aula.mp3" e "aula.mp4" na mesma pasta de saída: inclui a extensão para não colidir
    counts = Counter(str(j.base.resolve()).lower() for j in jobs)
    for j in jobs:
        if counts[str(j.base.resolve()).lower()] > 1:
            j.base = j.base.with_name(j.source.name)
    return jobs


def is_done(job: Job, formats: list[str]) -> bool:
    src_mtime = job.source.stat().st_mtime
    for fmt in formats:
        out = job.base.with_name(f"{job.base.name}.{fmt}")
        if not out.exists() or out.stat().st_mtime < src_mtime:
            return False
    return True


def run_diagnostics(model_dir: str | None) -> int:
    configure_environment()
    from ._env import _nvidia_lib_dirs, prepare_cuda_libraries

    print(f"transcritor {__version__}")
    print(f"Python {platform.python_version()} ({platform.platform()})")
    exe = ffmpeg_path()
    if exe:
        first = subprocess.run([exe, "-version"], capture_output=True, text=True).stdout.splitlines()[:1]
        print(f"ffmpeg: {exe}\n        {first[0] if first else '?'}")
    else:
        print("ffmpeg: não encontrado no PATH (usando o decodificador embutido PyAV)")

    libs = prepare_cuda_libraries()
    print(f"bibliotecas CUDA via pip: {', '.join(libs) or 'nenhuma'}"
          + (f" em {_nvidia_lib_dirs()[0].parent.parent}" if libs else ""))

    import ctranslate2
    import faster_whisper
    from faster_whisper.utils import _MODELS

    print(f"faster-whisper {faster_whisper.__version__} | ctranslate2 {ctranslate2.__version__}")
    gpus = ctranslate2.get_cuda_device_count()
    if gpus:
        types = sorted(ctranslate2.get_supported_compute_types("cuda"))
        print(f"GPUs CUDA: {gpus} (tipos: {', '.join(types)})")
        try:
            smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=10)
            for line in smi.stdout.strip().splitlines():
                print(f"           {line}")
        except (OSError, subprocess.SubprocessError):
            pass
    else:
        print("GPUs CUDA: nenhuma (a transcrição usará a CPU)")

    from huggingface_hub import try_to_load_from_cache

    print("modelos no cache:")
    for name in ("large-v3", "large-v3-turbo", "medium", "small"):
        cached = try_to_load_from_cache(_MODELS[name], "model.bin", cache_dir=model_dir)
        print(f"  {'[x]' if isinstance(cached, str) else '[ ]'} {name}")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    force_utf8_console()
    parser = build_parser()
    args = parser.parse_args(argv)

    configure_logging(args.verbose)

    if args.diagnostico:
        return run_diagnostics(args.pasta_modelos)

    try:
        formats = parse_formats(args.formatos)
    except ValueError as exc:
        parser.error(str(exc))
    candidates = tuple(c.strip().lower() for c in args.candidatos.split(",") if c.strip())
    if not candidates:
        parser.error("--candidatos não pode ser vazio")
    if args.lote < 1 or args.feixe < 1:
        parser.error("--lote e --feixe devem ser >= 1")
    if not args.entradas and not args.baixar_modelo:
        parser.print_help()
        return EXIT_USAGE

    files, missing = collect_inputs(args.entradas, args.recursivo)
    for m in missing:
        print(f"aviso: nada encontrado para '{m}'", file=sys.stderr)
    if args.entradas and not files:
        print("erro: nenhum arquivo de áudio/vídeo encontrado.", file=sys.stderr)
        return EXIT_USAGE

    jobs = plan_jobs(files, args.saida)
    pending = jobs if args.sobrescrever else [j for j in jobs if not is_done(j, formats)]
    skipped = len(jobs) - len(pending)
    if skipped and not args.silencioso:
        print(f"{skipped} arquivo(s) já transcrito(s) pulado(s) (use --sobrescrever para refazer).")
    if not pending and not args.baixar_modelo:
        return EXIT_OK

    # import tardio: carregar CTranslate2/faster-whisper leva alguns segundos
    from tqdm import tqdm

    from .engine import EngineError, Options, Transcriber
    from faster_whisper.tokenizer import _LANGUAGE_CODES

    lang = args.idioma.strip().lower()
    for code in (lang, *candidates):
        if code != "auto" and code not in _LANGUAGE_CODES:
            parser.error(f"código de idioma desconhecido: {code!r}")

    options = Options(language=lang, candidates=candidates, hotwords=args.termos, **engine_kwargs(args))
    transcriber = Transcriber(options, notify=lambda msg: tqdm.write(f"aviso: {msg}", file=sys.stderr))

    try:
        if not args.silencioso:
            print("Carregando o modelo...", flush=True)
        transcriber.load()
    except EngineError as exc:
        print(f"erro: {exc}", file=sys.stderr)
        return EXIT_FAILURES
    except KeyboardInterrupt:
        return EXIT_INTERRUPTED
    if not args.silencioso:
        print(f"Modelo {transcriber.model_name} em {transcriber.device.upper()} ({transcriber.compute_type}).")
    if args.baixar_modelo and not pending:
        return EXIT_OK

    ok, failed = 0, []
    total_audio = 0.0
    started = time.perf_counter()
    try:
        for n, job in enumerate(pending, 1):
            label = f"[{n}/{len(pending)}] {job.source.name}"
            bar = tqdm(total=100.0, desc=label, unit="%", disable=args.silencioso, leave=False,
                       bar_format="{desc} {percentage:3.0f}%|{bar}| {elapsed}<{remaining}", dynamic_ncols=True)

            def on_progress(fraction: float, bar=bar) -> None:
                bar.update(fraction * 100 - bar.n)

            try:
                result = transcriber.transcribe_file(job.source, on_progress)
                metadata = {
                    "source": str(job.source.resolve()),
                    "language": result.language,
                    "language_probability": round(result.language_probability, 4),
                    "language_seconds": {k: round(v, 1) for k, v in result.language_seconds.items()},
                    "duration": round(result.duration, 3),
                    "speech_duration": round(result.speech_duration, 3),
                    "model": result.model,
                    "device": result.device,
                    "compute_type": result.compute_type,
                    "mode": options.mode,
                    "repaired_clips": result.repaired_clips,
                    "processing_seconds": round(result.elapsed, 2),
                    "warnings": result.warnings,
                    "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "transcritor_version": __version__,
                }
                written = write_outputs(job.base, formats, result.segments, metadata)
            except (AudioError, RuntimeError, OSError, ValueError) as exc:
                bar.close()
                if isinstance(exc, EngineError):
                    raise
                failed.append((job.source, str(exc)))
                print(f"✗ {job.source.name}: {exc}", file=sys.stderr)
                if args.verbose:
                    traceback.print_exc()
                continue
            bar.close()

            ok += 1
            total_audio += result.duration
            if not args.silencioso:
                speed = result.duration / result.elapsed if result.elapsed > 0 else 0
                lang_info = result.language or "-"
                if len(result.language_seconds) > 1:
                    lang_info = "+".join(sorted(result.language_seconds, key=result.language_seconds.get, reverse=True))
                elif options.language == "auto" and result.language:
                    lang_info += f" {result.language_probability:.0%}"
                extra = f" | {result.repaired_clips} trecho(s) refeito(s)" if result.repaired_clips else ""
                print(f"✓ {job.source.name} | {_fmt_duration(result.duration)} de áudio em "
                      f"{_fmt_duration(result.elapsed)} ({speed:.1f}x) | idioma {lang_info}{extra}")
                print(f"  → {written[0].parent}{os.sep}{{{', '.join(w.name for w in written)}}}"
                      if len(written) > 1 else f"  → {written[0]}")
                for warning in result.warnings:
                    print(f"  aviso: {warning}")
    except KeyboardInterrupt:
        print("\nInterrompido. Arquivos já concluídos foram mantidos.", file=sys.stderr)
        return EXIT_INTERRUPTED
    except EngineError as exc:
        print(f"erro fatal: {exc}", file=sys.stderr)
        return EXIT_FAILURES

    if len(pending) > 1 or failed:
        elapsed = time.perf_counter() - started
        print(f"\nConcluído: {ok} ok, {len(failed)} com erro, {skipped} pulado(s) | "
              f"{_fmt_duration(total_audio)} de áudio em {_fmt_duration(elapsed)}.")
        for src, err in failed:
            print(f"  ✗ {src}: {err}", file=sys.stderr)
    return EXIT_FAILURES if failed else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
