"""Servidor web: envie um áudio pelo navegador e leia a transcrição na própria página.

    transcrever-web                      # http://127.0.0.1:8000
    transcrever-web --host 0.0.0.0      # acessível pela rede / atrás de um proxy reverso
"""

from __future__ import annotations

import argparse
import logging
import re
import secrets
import shutil
import sys
import tempfile
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from starlette.datastructures import UploadFile

from . import __version__
from ._env import force_utf8_console
from .audio import AudioError
from .cli import add_engine_arguments, configure_logging, engine_kwargs
from .postprocess import paragraph_blocks

log = logging.getLogger("transcritor.web")

STATIC = Path(__file__).with_name("static")
LANGUAGES = ("auto", "pt", "en")
MAX_TERMS_CHARS = 500
CHUNK_BYTES = 1024 * 1024


class QueueFull(Exception):
    pass


@dataclass
class Job:
    id: str
    filename: str
    language: str
    terms: str | None
    path: Path
    status: str = "queued"  # queued | processing | done | error
    progress: float = 0.0
    created: float = field(default_factory=time.time)
    finished: float | None = None
    result: dict[str, Any] | None = None
    error: str | None = None


def serialize_result(result) -> dict[str, Any]:
    return {
        "language": result.language,
        "language_probability": round(result.language_probability, 3),
        "languages": {k: round(v, 1) for k, v in result.language_seconds.items()},
        "duration": round(result.duration, 2),
        "elapsed": round(result.elapsed, 2),
        "paragraphs": [
            {"start": round(p.start, 2), "end": round(p.end, 2), "text": p.text, "language": p.language}
            for p in paragraph_blocks(result.segments)
        ],
        "warnings": result.warnings,
    }


def clean_filename(name: str) -> str:
    name = re.split(r"[\\/]", name)[-1]  # alguns navegadores mandam o caminho completo
    name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip()
    return name[:200] or "arquivo"


class JobManager:
    """Fila de transcrições atendida por uma única thread (a GPU processa um arquivo por vez)."""

    def __init__(self, transcriber, workdir: Path, max_queue: int = 20, retention: float = 3600):
        self.transcriber = transcriber
        self.base_options = transcriber.opt
        self.workdir = workdir
        self.max_queue = max_queue
        self.retention = retention
        self.jobs: dict[str, Job] = {}
        self.pending: list[str] = []
        self.current: Job | None = None
        self.load_error: str | None = None
        self.ready = threading.Event()
        self._cond = threading.Condition()
        self._stopping = False
        self._thread = threading.Thread(target=self._run, name="transcritor-worker", daemon=True)

    # ------------------------------------------------------------- API pública

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        with self._cond:
            self._stopping = True
            self._cond.notify_all()
        self._thread.join(timeout=5)

    def upload_path(self, filename: str) -> Path:
        suffix = Path(filename).suffix.lower()
        if not re.fullmatch(r"\.[a-z0-9]{1,8}", suffix):
            suffix = ""
        return self.workdir / f"{secrets.token_hex(16)}{suffix}"

    def submit(self, filename: str, path: Path, language: str, terms: str | None) -> Job:
        with self._cond:
            self._expire()
            if len(self.pending) >= self.max_queue:
                raise QueueFull
            job = Job(secrets.token_urlsafe(16), filename, language, terms, path)
            self.jobs[job.id] = job
            self.pending.append(job.id)
            self._cond.notify_all()
            return job

    def snapshot(self, job_id: str) -> dict[str, Any] | None:
        with self._cond:
            self._expire()
            job = self.jobs.get(job_id)
            if job is None:
                return None
            ahead = None
            if job.id in self.pending:
                ahead = self.pending.index(job.id) + (1 if self.current else 0)
            return {
                "id": job.id,
                "filename": job.filename,
                "status": job.status,
                "progress": round(job.progress, 3),
                "ahead": ahead,
                "result": job.result,
                "error": job.error,
            }

    def status(self) -> dict[str, Any]:
        with self._cond:
            busy = len(self.pending) + (1 if self.current else 0)
        return {
            "ready": self.ready.is_set() and not self.load_error,
            "error": self.load_error,
            "busy": busy,
            "model": self.transcriber.model_name or None,
            "device": self.transcriber.device or None,
        }

    # ------------------------------------------------------------------ worker

    def _run(self) -> None:
        try:
            self.transcriber.load()
            t = self.transcriber
            print(f"Modelo {t.model_name} pronto em {t.device.upper()} ({t.compute_type}).", flush=True)
        except Exception:
            log.exception("falha ao carregar o modelo")
            self.load_error = "Não foi possível carregar o modelo de transcrição no servidor."
        self.ready.set()

        while True:
            with self._cond:
                while not self.pending and not self._stopping:
                    self._cond.wait(timeout=60)
                    self._expire()
                if self._stopping:
                    return
                job = self.jobs[self.pending.pop(0)]
                job.status = "processing"
                self.current = job
            try:
                self._process(job)
            finally:
                with self._cond:
                    self.current = None

    def _process(self, job: Job) -> None:
        result, error = None, None
        try:
            if self.load_error:
                raise RuntimeError(self.load_error)
            hotwords = " ".join(t for t in (self.base_options.hotwords, job.terms) if t) or None
            self.transcriber.opt = replace(self.base_options, language=job.language, hotwords=hotwords)

            def on_progress(fraction: float) -> None:
                job.progress = fraction

            result = serialize_result(self.transcriber.transcribe_file(job.path, on_progress))
        except AudioError as exc:
            # mensagem clara para quem usa o site; o detalhe técnico fica só no log do servidor
            log.warning("falha ao ler %s: %s", job.filename, exc)
            if "não contém trilha de áudio" in str(exc):
                error = "Este arquivo não tem trilha de áudio."
            elif "vazia" in str(exc):
                error = "A trilha de áudio deste arquivo está vazia."
            else:
                error = "Não foi possível ler este arquivo. Verifique se é um áudio ou vídeo válido."
        except Exception:
            log.exception("falha ao transcrever %s", job.filename)
            error = self.load_error or "Ocorreu um erro inesperado ao transcrever este arquivo."
        finally:
            job.path.unlink(missing_ok=True)

        with self._cond:
            job.result, job.error = result, error
            job.status = "error" if error else "done"
            job.progress = 1.0 if result else job.progress
            job.finished = time.time()

    def _expire(self) -> None:
        """Esquece transcrições prontas há mais tempo que a retenção (chamado com o lock)."""
        limit = time.time() - self.retention
        for job_id in [j.id for j in self.jobs.values() if j.finished is not None and j.finished <= limit]:
            del self.jobs[job_id]


def create_app(manager: JobManager, max_bytes: int) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        manager.start()
        yield
        manager.stop()

    app = FastAPI(title="transcritor", version=__version__, lifespan=lifespan,
                  docs_url=None, redoc_url=None, openapi_url=None)
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    max_mb = max_bytes // (1024 * 1024)

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(page, headers={"Cache-Control": "no-cache"})

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        return {**manager.status(), "max_bytes": max_bytes}

    @app.post("/api/transcricoes", status_code=202)
    async def create(request: Request) -> JSONResponse:
        too_big = HTTPException(413, f"O arquivo passa do limite de {max_mb} MB.")
        length = request.headers.get("content-length", "")
        if length.isdigit() and int(length) > max_bytes + 64 * 1024:
            raise too_big

        form = await request.form(max_files=1, max_fields=4)
        try:
            upload = form.get("arquivo")
            if not isinstance(upload, UploadFile) or not upload.filename:
                raise HTTPException(400, "Envie um arquivo de áudio ou vídeo.")
            language = str(form.get("idioma") or "auto")
            if language not in LANGUAGES:
                raise HTTPException(400, "Idioma inválido.")
            terms = str(form.get("termos") or "").strip()[:MAX_TERMS_CHARS] or None

            path = manager.upload_path(upload.filename)
            try:
                size = 0
                with path.open("wb") as fh:
                    while chunk := await upload.read(CHUNK_BYTES):
                        size += len(chunk)
                        if size > max_bytes:
                            raise too_big
                        fh.write(chunk)
                if size == 0:
                    raise HTTPException(400, "O arquivo está vazio.")
                try:
                    job = manager.submit(clean_filename(upload.filename), path, language, terms)
                except QueueFull:
                    raise HTTPException(503, "O servidor está ocupado. Tente de novo em alguns minutos.") from None
            except BaseException:
                path.unlink(missing_ok=True)
                raise
        finally:
            await form.close()
        return JSONResponse(manager.snapshot(job.id), status_code=202)

    @app.get("/api/transcricoes/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        snap = manager.snapshot(job_id)
        if snap is None:
            raise HTTPException(404, "Esta transcrição não existe ou já expirou.")
        return snap

    return app


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="transcrever-web",
        description="Servidor web do transcritor: envie um áudio pelo navegador e leia o texto na página.",
    )
    g = p.add_argument_group("servidor")
    g.add_argument("--host", default="127.0.0.1",
                   help="endereço de escuta (padrão: 127.0.0.1, só este computador; 0.0.0.0 abre para a rede)")
    g.add_argument("--porta", type=int, default=8000, help="porta (padrão: 8000)")
    g.add_argument("--max-mb", type=int, default=2048, help="tamanho máximo por arquivo, em MB (padrão: 2048)")
    g.add_argument("--max-fila", type=int, default=20, help="arquivos aguardando na fila, no máximo (padrão: 20)")
    g.add_argument("--retencao", type=int, default=60,
                   help="minutos que o texto fica disponível depois de pronto (padrão: 60)")
    g.add_argument("--abrir", action="store_true", help="abre o navegador ao iniciar")
    add_engine_arguments(p)
    p.add_argument("-V", "--versao", action="version", version=f"transcritor {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    force_utf8_console()
    args = build_parser().parse_args(argv)
    configure_logging(args.verbose)

    import uvicorn

    from .engine import Options, Transcriber

    transcriber = Transcriber(Options(**engine_kwargs(args)),
                              notify=lambda msg: print(f"aviso: {msg}", file=sys.stderr, flush=True))
    workdir = Path(tempfile.mkdtemp(prefix="transcritor-web-"))
    manager = JobManager(transcriber, workdir, max_queue=args.max_fila, retention=args.retencao * 60)
    app = create_app(manager, args.max_mb * 1024 * 1024)

    shown_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    url = f"http://{shown_host}:{args.porta}"
    print(f"transcritor web em {url}  (Ctrl+C para parar)", flush=True)
    print("Carregando o modelo em segundo plano; a página já pode ser aberta.", flush=True)
    if args.abrir:
        threading.Timer(1.0, webbrowser.open, (url,)).start()
    try:
        uvicorn.run(app, host=args.host, port=args.porta, log_level="warning", proxy_headers=True)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
