"""Motor de transcrição: modelo, dispositivo, VAD, idioma, decodificação e recuperação de falhas."""

from __future__ import annotations

import gc
import logging
import os
import time
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from . import language as lang_mod
from ._env import configure_environment, prepare_cuda_libraries
from .audio import SAMPLE_RATE, load_audio
from .postprocess import (
    Segment, Word, clean_segments, compression_ratio, lacks_punctuation, missing_speech, snap_to_silences,
    split_sentences,
)

configure_environment()

import ctranslate2  # noqa: E402
from faster_whisper import BatchedInferencePipeline, WhisperModel  # noqa: E402
from faster_whisper.audio import pad_or_trim  # noqa: E402
from faster_whisper.vad import VadOptions, get_speech_timestamps  # noqa: E402

log = logging.getLogger("transcritor")

MAX_CLIP = 29.5  # o Whisper enxerga janelas de 30 s
MAX_GAP_IN_CLIP = 3.0  # silêncio máximo dentro de um mesmo trecho
CLIPS_PER_CALL = 64  # limita a memória de features em áudios muito longos
VAD_PAD_MS = 300
TEMPERATURES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
COMPRESSION_LIMIT = 2.4  # acima disso o texto é repetitivo demais (loop)
LOGPROB_LIMIT = -1.0
NO_SPEECH_LIMIT = 0.6

# texto "anterior" fictício e bem pontuado: mantém o modelo no estilo com pontuação e acentos
PUNCTUATED_PROMPTS = {
    "pt": "Bom dia. Hoje, vamos falar sobre vários assuntos: trabalho, família e planos para o futuro.",
    "en": "Good morning. Today, we're going to talk about several topics: work, family, and plans for the future.",
}

ProgressFn = Callable[[float], None]


class EngineError(RuntimeError):
    """Erro fatal (modelo inexistente, GPU obrigatória ausente...): não adianta tentar o próximo arquivo."""


@dataclass
class Options:
    model: str = "auto"  # auto | large-v3 | large-v3-turbo | medium | small | ... | pasta local | repo HF
    device: str = "auto"  # auto | cuda | cpu
    compute_type: str = "auto"
    language: str = "auto"  # auto (detecta por trecho entre os candidatos) | código (pt, en, ...)
    candidates: tuple[str, ...] = ("pt", "en")
    mode: str = "lote"  # lote (rápido, com reparo dos trechos suspeitos) | sequencial
    batch_size: int = 8
    beam_size: int = 5
    word_timestamps: bool = True
    vad: bool = True
    vad_threshold: float = 0.5
    initial_prompt: str | None = None
    hotwords: str | None = None
    model_dir: str | None = None
    offline: bool = False
    normalize: bool = False
    cpu_threads: int = 0


@dataclass
class Clip:
    start: float
    end: float
    language: str | None = None

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class TranscriptionResult:
    segments: list[Segment]
    language: str | None
    language_probability: float
    duration: float
    speech_duration: float
    model: str
    device: str
    compute_type: str
    elapsed: float = 0.0
    language_seconds: dict[str, float] = field(default_factory=dict)
    repaired_clips: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.segments)


def merge_regions(
    regions: Iterable[tuple[float, float]], max_len: float = MAX_CLIP, max_gap: float = MAX_GAP_IN_CLIP
) -> list[Clip]:
    """Junta regiões de fala vizinhas em trechos de até `max_len` segundos.

    Mantém o áudio original entre as regiões (sem "colar" pedaços), o que preserva
    a naturalidade da fala para o modelo e os tempos exatos.
    """
    clips: list[Clip] = []
    for start, end in regions:
        if end <= start:
            continue
        if clips and end - clips[-1].start <= max_len and start - clips[-1].end <= max_gap:
            clips[-1].end = end
            continue
        while end - start > max_len:
            clips.append(Clip(start, start + max_len))
            start += max_len
        clips.append(Clip(start, end))
    return clips


def pad_regions(regions: list[tuple[float, float]], pad: float, duration: float) -> list[tuple[float, float]]:
    """Adiciona margem às regiões de fala sem invadir a metade do silêncio vizinho."""
    out = []
    for i, (start, end) in enumerate(regions):
        lo = 0.0 if i == 0 else (regions[i - 1][1] + start) / 2
        hi = duration if i == len(regions) - 1 else (end + regions[i + 1][0]) / 2
        out.append((max(lo, start - pad), min(hi, end + pad)))
    return out


class _Progress:
    def __init__(self, clips: list[Clip], callback: ProgressFn | None):
        self.durations = [c.duration for c in clips]
        self.total = sum(self.durations) or 1.0
        self.done: set[int] = set()
        self.value = 0.0
        self.callback = callback
        self._emit()

    def complete(self, indices: Iterable[int]) -> None:
        for i in indices:
            if i not in self.done:
                self.done.add(i)
                self.value += self.durations[i]
        self._emit()

    def _emit(self) -> None:
        if self.callback:
            self.callback(min(1.0, self.value / self.total))


def _is_oom(msg: str) -> bool:
    return "out of memory" in msg or "alloc_failed" in msg or "cudaerrormemoryallocation" in msg


def _first_line(exc: BaseException) -> str:
    text = str(exc).strip()
    return text.splitlines()[0] if text else type(exc).__name__


class Transcriber:
    def __init__(self, options: Options | None = None, notify: Callable[[str], None] | None = None):
        self.opt = options or Options()
        self.notify = notify or log.warning
        self.model: WhisperModel | None = None
        self.pipeline: BatchedInferencePipeline | None = None
        self.device = ""
        self.compute_type = ""
        self.model_name = ""
        self.batch_size = max(1, self.opt.batch_size)
        self._repaired = 0

    # ------------------------------------------------------------------ modelo

    def load(self) -> None:
        if self.model is not None:
            return
        device = self._resolve_device()
        try:
            self._load(device)
        except EngineError:
            raise
        except Exception as exc:
            if device == "cuda" and self.opt.device == "auto":
                self.notify(f"Não foi possível usar a GPU ({_first_line(exc)}). Usando a CPU.")
                self._release()
                self._load("cpu")
            else:
                raise EngineError(f"Falha ao carregar o modelo: {_first_line(exc)}") from exc

    def _resolve_device(self) -> str:
        if self.opt.device == "cpu":
            return "cpu"
        prepare_cuda_libraries()
        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda"
        if self.opt.device == "cuda":
            raise EngineError("--dispositivo cuda foi pedido, mas nenhuma GPU NVIDIA/CUDA foi encontrada.")
        return "cpu"

    def _model_for(self, device: str) -> str:
        if self.opt.model != "auto":
            return self.opt.model
        # large-v3 é o mais preciso em PT-BR; o turbo é ~6x mais rápido e quase tão bom na CPU
        return "large-v3" if device == "cuda" else "large-v3-turbo"

    def _compute_for(self, device: str) -> str:
        if self.opt.compute_type != "auto":
            return self.opt.compute_type
        supported = ctranslate2.get_supported_compute_types(device)
        prefs = ("float16", "int8_float16", "float32") if device == "cuda" else ("int8", "int8_float32", "float32")
        return next((c for c in prefs if c in supported), "default")

    def _load(self, device: str) -> None:
        name = self._model_for(device)
        compute = self._compute_for(device)
        threads = self.opt.cpu_threads or max(4, (os.cpu_count() or 8) // 2)
        kwargs = dict(device=device, compute_type=compute, download_root=self.opt.model_dir, cpu_threads=threads)

        model = None
        if not Path(name).is_dir():
            # tenta o cache local primeiro: funciona offline e não consulta a rede à toa
            try:
                model = WhisperModel(name, local_files_only=True, **kwargs)
            except ValueError as exc:  # nome de modelo inválido
                raise EngineError(str(exc)) from exc
            except Exception as exc:
                if not _is_not_cached(exc):
                    raise
                if self.opt.offline:
                    raise EngineError(f"O modelo '{name}' não está no cache local e o modo offline está ativo.") from exc
                self.notify(f"Baixando o modelo '{name}' (apenas na primeira vez; large-v3 tem ~3 GB)...")
        if model is None:
            model = WhisperModel(name, local_files_only=self.opt.offline, **kwargs)

        if device == "cuda":
            # força a inicialização do cuBLAS/kernels agora, para que um problema de
            # GPU apareça aqui (com fallback para CPU) e não no meio de um arquivo
            model.detect_language(audio=np.zeros(SAMPLE_RATE, dtype=np.float32))

        self.model = model
        self.pipeline = BatchedInferencePipeline(model)
        self.device, self.compute_type, self.model_name = device, compute, name

    def _release(self) -> None:
        self.model = None
        self.pipeline = None
        gc.collect()

    # ----------------------------------------------------------- transcrição

    def transcribe_file(self, path: Path, progress: ProgressFn | None = None) -> TranscriptionResult:
        audio = load_audio(Path(path), normalize=self.opt.normalize)
        return self.transcribe(audio, progress)

    def transcribe(self, audio: np.ndarray, progress: ProgressFn | None = None) -> TranscriptionResult:
        """Transcreve um array float32 mono 16 kHz."""
        self.load()
        t0 = time.perf_counter()
        duration = len(audio) / SAMPLE_RATE
        clips, silences = self._speech_regions(audio)
        speech = sum(c.duration for c in clips)

        if not clips:
            if progress:
                progress(1.0)
            return TranscriptionResult(
                segments=[], language=None, language_probability=0.0, duration=duration,
                speech_duration=0.0, model=self.model_name, device=self.device,
                compute_type=self.compute_type, elapsed=time.perf_counter() - t0,
                warnings=["nenhuma fala detectada"],
            )

        while True:
            try:
                result = self._run(audio, clips, silences, progress)
                break
            except RuntimeError as exc:
                if isinstance(exc, EngineError) or not self._recover(exc):
                    raise

        result.duration = duration
        result.speech_duration = speech
        result.elapsed = time.perf_counter() - t0
        return result

    def _recover(self, exc: RuntimeError) -> bool:
        """Decide se dá para tentar de novo após um erro de GPU."""
        if self.device != "cuda":
            return False
        msg = str(exc).lower()
        if _is_oom(msg) and self.batch_size > 1:
            self.batch_size = max(1, self.batch_size // 2)
            self.notify(f"Memória da GPU insuficiente; tentando de novo com lote {self.batch_size}.")
            return True
        if self.opt.device == "auto" and any(k in msg for k in ("cuda", "cublas", "cudnn", "gpu")):
            self.notify(f"Erro na GPU ({_first_line(exc)}). Continuando na CPU.")
            self._release()
            self._load("cpu")
            return True
        return False

    def _speech_regions(self, audio: np.ndarray) -> tuple[list[Clip], list[tuple[float, float]]]:
        """Retorna (trechos para o modelo, silêncios detectados pelo VAD)."""
        duration = len(audio) / SAMPLE_RATE
        if duration < 0.2:
            return [], []
        if not self.opt.vad:
            starts = np.arange(0.0, duration, MAX_CLIP)
            clips = [Clip(float(s), float(min(s + MAX_CLIP, duration))) for s in starts if duration - s >= 0.2]
            return clips, []
        vad = VadOptions(
            threshold=self.opt.vad_threshold,
            min_speech_duration_ms=100,  # não descarta respostas curtas como "Sim."
            min_silence_duration_ms=300,
            speech_pad_ms=0,  # sem margem: os silêncios medidos são os reais
            max_speech_duration_s=MAX_CLIP - 2 * VAD_PAD_MS / 1000 - 0.2,
        )
        stamps = get_speech_timestamps(audio, vad, sampling_rate=SAMPLE_RATE)
        raw = [(t["start"] / SAMPLE_RATE, min(t["end"] / SAMPLE_RATE, duration)) for t in stamps]
        silences = [(a[1], b[0]) for a, b in zip(raw, raw[1:]) if b[0] - a[1] >= 0.1]
        return merge_regions(pad_regions(raw, VAD_PAD_MS / 1000, duration)), silences

    def _run(
        self, audio: np.ndarray, clips: list[Clip], silences: list[tuple[float, float]], progress: ProgressFn | None
    ) -> TranscriptionResult:
        self._repaired = 0
        warnings: list[str] = []
        main_lang, main_prob, lang_warning = self._assign_languages(audio, clips)

        tracker = _Progress(clips, progress)
        per_clip: dict[int, list[Segment]] = {}
        for lang, indices in self._language_groups(clips):
            if self.opt.mode == "sequencial":
                per_clip.update(self._decode_sequential(audio, clips, indices, lang, tracker))
            else:
                per_clip.update(self._decode_batched(audio, clips, indices, lang, tracker))
        self._repaired += self._fix_unpunctuated(audio, clips, per_clip)
        tracker.complete(range(len(clips)))

        segments = [seg for i in sorted(per_clip) for seg in per_clip[i]]
        segments = snap_to_silences(clean_segments(segments), silences)
        sentences = split_sentences(segments)
        if not sentences:
            # só silêncio/ruído: a detecção de idioma não significa nada
            main_lang, main_prob, lang_warning = None, 0.0, None
            warnings.append("nenhuma fala detectada")
        if lang_warning:
            warnings.append(lang_warning)

        seconds: dict[str, float] = defaultdict(float)
        for i, c in enumerate(clips):
            if per_clip.get(i):
                seconds[c.language or "?"] += c.duration
        return TranscriptionResult(
            segments=sentences, language=main_lang, language_probability=main_prob,
            duration=0.0, speech_duration=0.0, model=self.model_name, device=self.device,
            compute_type=self.compute_type, language_seconds=dict(seconds),
            repaired_clips=self._repaired, warnings=warnings,
        )

    # ---------------------------------------------------------------- idioma

    def _detect(self, audio: np.ndarray, clips: list[Clip]) -> list[lang_mod.LanguageVote]:
        """Detecção de idioma de cada trecho, em lotes (barato na GPU)."""
        fe = self.model.feature_extractor
        votes: list[lang_mod.LanguageVote] = []
        for k in range(0, len(clips), self.batch_size):
            group = clips[k : k + self.batch_size]
            feats = np.stack([
                pad_or_trim(fe(audio[int(c.start * SAMPLE_RATE) : int(c.end * SAMPLE_RATE)])[..., : fe.nb_max_frames])
                for c in group
            ])
            results = self.model.model.detect_language(self.model.encode(feats))
            for clip, probs in zip(group, results):
                vote = lang_mod.restrict([(token[2:-2], p) for token, p in probs], self.opt.candidates)
                vote.weight = clip.duration
                votes.append(vote)
        return votes

    def _assign_languages(self, audio: np.ndarray, clips: list[Clip]) -> tuple[str, float, str | None]:
        choice = self.opt.language
        cands = self.opt.candidates
        if choice != "auto":
            for c in clips:
                c.language = choice
            return choice, 1.0, None

        # cada trecho fica no idioma principal, salvo evidência forte de outro idioma:
        # funciona tanto para áudios de um idioma só quanto para os que alternam PT/EN
        votes = self._detect(audio, clips)
        lang, conf, coverage = lang_mod.decide(votes, cands)
        labels = lang_mod.label_clips(votes, [c.duration for c in clips], lang)
        for c, label in zip(clips, labels):
            c.language = label

        warning = None
        if coverage < 0.4:
            others = sorted({v.top for v in votes if v.top and v.top not in cands})
            hint = f" (o Whisper sugere: {', '.join(others)})" if others else ""
            warning = (
                f"o áudio não parece estar em {'/'.join(cands)}{hint}; transcrito como '{lang}'. "
                "Use --idioma <código> se for outro idioma."
            )
        return lang, conf, warning

    @staticmethod
    def _language_groups(clips: list[Clip]) -> list[tuple[str | None, list[int]]]:
        groups: dict[str | None, list[int]] = defaultdict(list)
        for i, c in enumerate(clips):
            groups[c.language].append(i)
        return list(groups.items())

    # ---------------------------------------------------------- decodificação

    def _style_prompt(self, lang: str | None) -> str | None:
        """Prompt usado em todo trecho: texto pontuado no idioma + o --contexto do usuário.

        Sem ele, o modo em lote do Whisper produz texto sem pontuação/acentos em
        boa parte dos trechos (medido: 14 de 46 trechos num audiolivro em PT; 0 com o prompt).
        """
        parts = [PUNCTUATED_PROMPTS.get(lang or ""), self.opt.initial_prompt]
        return " ".join(p.strip() for p in parts if p and p.strip()) or None

    def _common_kwargs(self, language: str | None) -> dict:
        return dict(
            language=language,
            beam_size=self.opt.beam_size,
            word_timestamps=self.opt.word_timestamps,
            vad_filter=False,  # o VAD já foi aplicado na criação dos trechos
        )

    def _batched_call(
        self, audio: np.ndarray, clips: list[Clip], indices: list[int], lang: str | None,
        tracker: _Progress | None = None,
    ) -> dict[int, list]:
        """Decodifica trechos em lote. Retorna {índice do trecho: segmentos do faster-whisper}."""
        result: dict[int, list] = {i: [] for i in indices}
        fps = self.model.frames_per_second
        for k in range(0, len(indices), CLIPS_PER_CALL):
            part = indices[k : k + CLIPS_PER_CALL]
            starts = [clips[i].start for i in part]
            by_seek = {int(int(clips[i].start * SAMPLE_RATE) / SAMPLE_RATE * fps): pos for pos, i in enumerate(part)}
            generator, _ = self.pipeline.transcribe(
                audio,
                clip_timestamps=[{"start": clips[i].start, "end": clips[i].end} for i in part],
                batch_size=self.batch_size,
                # só texto + alinhamento por palavra (como o WhisperX): mais rápido e mais estável
                without_timestamps=self.opt.word_timestamps,
                initial_prompt=self._style_prompt(lang),
                hotwords=self.opt.hotwords or None,
                **self._common_kwargs(lang),
            )
            for seg in generator:
                pos = by_seek.get(seg.seek)
                if pos is None:
                    pos = max(0, bisect_right(starts, seg.start + 0.01) - 1)
                result[part[pos]].append(seg)
                if tracker is not None:
                    tracker.complete(part[:pos])
            if tracker is not None:
                tracker.complete(part)
        return result

    def _decode_batched(
        self, audio: np.ndarray, clips: list[Clip], indices: list[int], lang: str | None, tracker: _Progress
    ) -> dict[int, list[Segment]]:
        raw = self._batched_call(audio, clips, indices, lang, tracker)
        return {i: self._check_clip(audio, clips, i, segs) for i, segs in raw.items()}

    def _check_clip(self, audio: np.ndarray, clips: list[Clip], index: int, fw_segments: list) -> list[Segment]:
        """Controle de qualidade do modo em lote, que não tem o fallback de temperatura do Whisper."""
        if not fw_segments:
            return []
        clip = clips[index]
        avg_lp = min(s.avg_logprob for s in fw_segments)
        no_speech = max(s.no_speech_prob for s in fw_segments)
        if no_speech > NO_SPEECH_LIMIT and avg_lp < LOGPROB_LIMIT:
            return []  # silêncio/ruído transcrito como texto
        text = "".join(s.text for s in fw_segments)
        if compression_ratio(text) > COMPRESSION_LIMIT or avg_lp < LOGPROB_LIMIT:
            # trecho suspeito (loop ou baixa confiança): refaz com o decodificador sequencial
            self._repaired += 1
            log.debug("refazendo trecho %.1f-%.1f s (loop/baixa confiança)", clip.start, clip.end)
            return self._decode_sequential(audio, clips, [index], clip.language, None)[index]
        converted = [self._convert(s, clip.language) for s in fw_segments]
        # Sem VAD os trechos cobrem silêncio e ruído, onde pouco texto é o esperado; refazer ali só faz o
        # sequencial inventar frases ("So, let's get started." em ruído branco).
        if self.opt.vad and missing_speech(text, clip.duration):
            log.debug("refazendo trecho %.1f-%.1f s (texto curto demais para a fala)", clip.start, clip.end)
            redone = self._decode_sequential(audio, clips, [index], clip.language, None)[index]
            if len(" ".join(s.text for s in redone).split()) > len(text.split()):
                self._repaired += 1
                return redone
        return converted

    def _decode_sequential(
        self, audio: np.ndarray, clips: list[Clip], indices: list[int], lang: str | None,
        tracker: _Progress | None,
    ) -> dict[int, list[Segment]]:
        stamps = [t for i in indices for t in (clips[i].start, clips[i].end)]
        starts = [clips[i].start for i in indices]
        # Com condition_on_previous_text=False o initial_prompt só vale para a 1ª janela;
        # os "hotwords" entram em todas, então o prompt de estilo vai junto com eles.
        persistent = " ".join(p for p in (self._style_prompt(lang), self.opt.hotwords) if p) or None
        generator, _ = self.model.transcribe(
            audio,
            clip_timestamps=stamps,
            temperature=list(TEMPERATURES),
            compression_ratio_threshold=COMPRESSION_LIMIT,
            log_prob_threshold=LOGPROB_LIMIT,
            no_speech_threshold=NO_SPEECH_LIMIT,
            condition_on_previous_text=False,  # evita que um erro se propague em cascata
            hotwords=persistent,
            **self._common_kwargs(lang),
        )
        out: dict[int, list[Segment]] = {i: [] for i in indices}
        for seg in generator:
            pos = max(0, bisect_right(starts, seg.start + 0.01) - 1)
            out[indices[pos]].append(self._convert(seg, lang))
            if tracker is not None:
                tracker.complete(indices[:pos])
        if tracker is not None:
            tracker.complete(indices)
        return out

    def _fix_unpunctuated(self, audio: np.ndarray, clips: list[Clip], per_clip: dict[int, list[Segment]]) -> int:
        """Rede de segurança para o modo "tudo minúsculo, sem pontuação nem acentos" do Whisper.

        Os trechos afetados são refeitos pelo outro decodificador (lote <-> sequencial)
        e a nova versão só é aceita se vier pontuada e sem loops.
        """
        groups: dict[str | None, list[int]] = defaultdict(list)
        for i, segs in per_clip.items():
            if segs and lacks_punctuation(" ".join(s.text for s in segs)):
                groups[clips[i].language].append(i)
        fixed = 0
        for lang, indices in groups.items():
            if self.opt.mode == "sequencial":
                raw = self._batched_call(audio, clips, indices, lang)
                redone = {i: [self._convert(s, lang) for s in segs] for i, segs in raw.items()}
            else:
                redone = self._decode_sequential(audio, clips, indices, lang, None)
            for i, segs in redone.items():
                text = " ".join(s.text for s in segs)
                if segs and not lacks_punctuation(text) and compression_ratio(text) <= COMPRESSION_LIMIT:
                    log.debug("pontuação restaurada no trecho %.1f-%.1f s", clips[i].start, clips[i].end)
                    per_clip[i] = segs
                    fixed += 1
        return fixed

    @staticmethod
    def _convert(seg, language: str | None) -> Segment:
        words = [Word(w.start, w.end, w.word, w.probability) for w in (seg.words or [])]
        return Segment(
            start=seg.start, end=seg.end, text=seg.text, words=words, language=language,
            avg_logprob=seg.avg_logprob, no_speech_prob=seg.no_speech_prob,
        )


def _is_not_cached(exc: BaseException) -> bool:
    try:
        from huggingface_hub.errors import LocalEntryNotFoundError
    except ImportError:  # versões antigas do huggingface_hub
        from huggingface_hub.utils import LocalEntryNotFoundError
    while exc is not None:
        if isinstance(exc, (LocalEntryNotFoundError, FileNotFoundError)):
            return True
        exc = exc.__cause__ or exc.__context__
    return False
