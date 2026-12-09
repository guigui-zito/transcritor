"""Limpeza do texto transcrito e re-segmentação em frases e legendas."""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_right
import zlib
from dataclasses import dataclass, field, replace


@dataclass
class Word:
    start: float
    end: float
    text: str  # como o Whisper produz: normalmente com espaço à esquerda (" palavra")
    probability: float = 1.0


@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)
    language: str | None = None
    avg_logprob: float | None = None
    no_speech_prob: float | None = None


@dataclass
class Cue:
    start: float
    end: float
    text: str  # pode conter uma quebra de linha


def compression_ratio(text: str) -> float:
    data = text.encode("utf-8")
    return len(data) / len(zlib.compress(data)) if data else 0.0


def lacks_punctuation(text: str, min_words: int = 15) -> bool:
    """Texto longo sem nenhum sinal de pontuação: sintoma de decodificação degenerada."""
    return len(text.split()) >= min_words and not re.search(r"[.,!?;:…]", text)


def missing_speech(text: str, duration: float, min_duration: float = 10.0, min_words_per_second: float = 0.5) -> bool:
    """Trecho longo de fala que voltou com quase nenhum texto.

    Acontece no modo em lote quando a janela mistura idiomas: o Whisper pode devolver só a parte
    no outro idioma (às vezes traduzida) e descartar o resto. Fala lenta fica perto de 1,5 palavra/s.
    """
    return duration >= min_duration and len(text.split()) < duration * min_words_per_second


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[^\w\s.]", " ", text)
    return re.sub(r"\s+", " ", text).strip(" .")


def _token_key(token: str) -> str:
    return re.sub(r"[^\w]", "", token.lower())


# Frases que o Whisper "inventa" em silêncio/ruído, aprendidas de legendas do treino.
# As de créditos praticamente nunca são fala real; as demais só são descartadas quando
# ocupam o trecho inteiro e o modelo estava inseguro (fala real tem confiança alta).
_CREDIT_PATTERNS = [
    re.compile(p)
    for p in (
        r"amara\.?\s?org",
        r"^legendas? (pela|da) comunidade",
        r"^(legendas?|legendado|legendagem|tradu[cç][aã]o|transcri[cç][aã]o)( e \w+)? (por|by)\b",
        r"^(subtitles?|captions?|transcription|transcribed|translated)( and \w+)? by\b",
        r"^sous-titr",
    )
]
_SUSPECT_PHRASES = {
    _normalize(p)
    for p in (
        "obrigado", "obrigada", "muito obrigado", "muito obrigada", "tchau", "tchau tchau",
        "thank you", "thanks", "thank you very much", "thank you so much", "bye", "bye bye", "you",
        "obrigado por assistir", "obrigada por assistir", "obrigado por assistirem",
        "obrigado por assistir ao vídeo", "obrigada por assistir ao vídeo",
        "inscreva-se no canal", "se inscreva no canal", "não se esqueça de se inscrever no canal",
        "deixe seu like", "deixe o seu like", "ative o sininho", "até o próximo vídeo",
        "thanks for watching", "thank you for watching", "thank you so much for watching",
        "please subscribe", "like and subscribe", "don't forget to subscribe",
        "see you in the next video",
    )
}


def is_hallucination(seg: Segment) -> bool:
    norm = _normalize(seg.text)
    if not norm:
        return True
    if len(norm.split()) <= 14 and any(p.search(norm) for p in _CREDIT_PATTERNS):
        return True
    if norm.rstrip("!") in _SUSPECT_PHRASES:
        unsure = (
            (seg.avg_logprob is not None and seg.avg_logprob < -0.6)
            or (seg.no_speech_prob is not None and seg.no_speech_prob > 0.3)
            or (bool(seg.words) and sum(w.probability for w in seg.words) / len(seg.words) < 0.6)
        )
        return unsure
    return False


def repetition_keep_mask(tokens: list[str], max_ngram: int = 10, min_repeats: int = 5) -> list[bool]:
    """Marca para descarte sequências repetidas em loop ("obrigado obrigado obrigado...").

    Um trecho de 1..max_ngram tokens repetido `min_repeats` vezes ou mais seguidas
    é reduzido a uma única ocorrência.
    """
    keys = [_token_key(t) for t in tokens]
    n = len(keys)
    keep = [True] * n
    i = 0
    while i < n:
        advanced = False
        for size in range(1, max_ngram + 1):
            if i + size * min_repeats > n:
                break
            unit = keys[i : i + size]
            if not any(unit):
                continue
            count, j = 1, i + size
            while keys[j : j + size] == unit:
                count += 1
                j += size
            if count >= min_repeats:
                for k in range(i + size, j):
                    keep[k] = False
                i = j
                advanced = True
                break
        if not advanced:
            i += 1
    return keep


def _collapse_segment_repetitions(seg: Segment) -> Segment:
    if seg.words:
        mask = repetition_keep_mask([w.text for w in seg.words])
        if all(mask):
            return seg
        words = [w for w, k in zip(seg.words, mask) if k]
        return replace(seg, words=words, text="".join(w.text for w in words).strip(), end=words[-1].end)
    tokens = seg.text.split()
    mask = repetition_keep_mask(tokens)
    if all(mask):
        return seg
    return replace(seg, text=" ".join(t for t, k in zip(tokens, mask) if k))


def clean_segments(segments: list[Segment]) -> list[Segment]:
    """Remove alucinações conhecidas, loops de repetição e segmentos vazios."""
    out: list[Segment] = []
    for seg in segments:
        seg.words = [w for w in seg.words if w.text.strip()]
        seg.text = re.sub(r"\s+", " ", seg.text).strip()
        if not seg.text or is_hallucination(seg):
            continue
        seg = _collapse_segment_repetitions(seg)
        out.append(seg)

    # mesmo segmento repetido em sequência (loop entre segmentos)
    result: list[Segment] = []
    run = 0
    for seg in out:
        if result and _normalize(seg.text) == _normalize(result[-1].text):
            run += 1
            if run >= 2:
                continue
        else:
            run = 0
        result.append(seg)
    return result


def snap_to_silences(segments: list[Segment], silences: list[tuple[float, float]]) -> list[Segment]:
    """Corrige palavras "esticadas" sobre pausas usando os silêncios detectados pelo VAD.

    O alinhamento do Whisper costuma fazer a palavra antes de uma pausa terminar
    só quando a próxima começa. Isso atrasa legendas e esconde as pausas que
    separam frases e parágrafos.
    """
    if not silences:
        return segments
    starts = [s0 for s0, _ in silences]
    for seg in segments:
        for w in seg.words:
            i = bisect_right(starts, w.end) - 1
            while i >= 0 and silences[i][1] > w.start:
                s0, s1 = silences[i]
                before, after = s0 - w.start, w.end - s1  # quanto da palavra cai fora da pausa
                inside = min(w.end, s1) - max(w.start, s0)
                if before <= 0 and after <= 0:
                    pass  # palavra inteira dentro do "silêncio": o VAD pode ter errado
                elif after > before or (inside >= 0.5 * (w.end - w.start) and before < 0.25):
                    # lado direito; o alinhamento do Whisper costuma adiantar o início das palavras
                    w.start, w.end = s1, max(w.end, s1 + 0.05)
                else:
                    w.end = s0  # lado esquerdo
                i -= 1
        if seg.words:
            seg.start, seg.end = seg.words[0].start, seg.words[-1].end
    return segments


_SENTENCE_END = re.compile(r"[.!?…]+[\"'”»)\]]*$")
_CLAUSE_END = re.compile(r"[,;:–—]+[\"'”»)\]]*$")


def split_sentences(
    segments: list[Segment], max_pause: float = 1.0, max_words: int = 60
) -> list[Segment]:
    """Re-segmenta por frases usando os tempos de cada palavra.

    Segmentos sem palavras (tempos por palavra desligados) são mantidos como estão.
    """
    sentences: list[Segment] = []
    current: list[Word] = []
    current_lang: str | None = None

    def flush() -> None:
        nonlocal current
        if current:
            text = "".join(w.text for w in current).strip()
            sentences.append(
                Segment(start=current[0].start, end=current[-1].end, text=text,
                        words=current, language=current_lang)
            )
        current = []

    for seg in segments:
        if not seg.words:
            flush()
            sentences.append(seg)
            continue
        for w in seg.words:
            if current and (w.start - current[-1].end > max_pause or seg.language != current_lang):
                flush()
            current_lang = seg.language
            current.append(w)
            if _SENTENCE_END.search(w.text.strip()) or len(current) >= max_words:
                flush()
    flush()
    return sentences


def wrap_lines(text: str, width: int = 42) -> str:
    """Quebra em até duas linhas equilibradas (padrão de legendas)."""
    if len(text) <= width:
        return text
    words = text.split()
    best, best_score = None, None
    for i in range(1, len(words)):
        a, b = " ".join(words[:i]), " ".join(words[i:])
        score = max(len(a), len(b))
        if best_score is None or score < best_score:
            best, best_score = f"{a}\n{b}", score
    return best or text


def build_cues(
    sentences: list[Segment],
    max_chars: int = 84,
    max_duration: float = 7.0,
    line_width: int = 42,
    min_duration: float = 0.7,
    pause: float = 0.3,
) -> list[Cue]:
    """Divide frases em legendas legíveis (até 2 linhas, até ~7 s cada)."""
    raw: list[Cue] = []
    for sent in sentences:
        if not sent.words:
            raw.append(Cue(sent.start, sent.end, sent.text))
            continue
        chunk: list[Word] = []
        for w in sent.words:
            if chunk:
                text_len = len("".join(x.text for x in chunk + [w]).strip())
                too_long = text_len > max_chars or (w.end - chunk[0].start) > max_duration
                # prefere quebrar após vírgula quando a legenda já está razoavelmente cheia
                soft = _CLAUSE_END.search(chunk[-1].text.strip()) and text_len > max_chars * 0.6
                # pausas na fala são os melhores pontos de corte
                paused = w.start - chunk[-1].end >= pause and text_len > 12
                if too_long or soft or paused:
                    raw.append(Cue(chunk[0].start, chunk[-1].end, "".join(x.text for x in chunk).strip()))
                    chunk = []
            chunk.append(w)
        if chunk:
            raw.append(Cue(chunk[0].start, chunk[-1].end, "".join(x.text for x in chunk).strip()))

    # tempos monotônicos, sem sobreposição e com duração mínima legível
    cues: list[Cue] = []
    for i, cue in enumerate(raw):
        start = max(cue.start, cues[-1].end if cues else 0.0)
        end = max(cue.end, start + min_duration)
        if i + 1 < len(raw):
            end = min(end, max(raw[i + 1].start, start + 0.1))
        cues.append(Cue(round(start, 3), round(end, 3), wrap_lines(cue.text, line_width)))
    return cues


@dataclass
class Paragraph:
    start: float
    end: float
    text: str
    language: str | None = None


def paragraph_blocks(sentences: list[Segment], gap: float = 2.0, max_chars: int = 700) -> list[Paragraph]:
    """Agrupa frases em parágrafos (quebra em pausas longas, troca de idioma ou tamanho)."""
    paras: list[Paragraph] = []
    current: list[Segment] = []

    def flush() -> None:
        if current:
            text = " ".join(s.text for s in current)
            paras.append(Paragraph(current[0].start, current[-1].end, text, current[0].language))
            current.clear()

    for sent in sentences:
        prev = current[-1] if current else None
        if prev is not None and (
            sent.start - prev.end >= gap
            or sent.language != prev.language
            or sum(len(s.text) for s in current) > max_chars
        ):
            flush()
        current.append(sent)
    flush()
    return paras


def paragraphs(sentences: list[Segment], gap: float = 2.0, max_chars: int = 700) -> list[str]:
    return [p.text for p in paragraph_blocks(sentences, gap, max_chars)]
