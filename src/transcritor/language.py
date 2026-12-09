"""Detecção de idioma restrita aos idiomas esperados (padrão: português e inglês).

O Whisper às vezes confunde português com espanhol/galego em trechos curtos ou
ruidosos. Restringir a escolha aos candidatos elimina esse tipo de erro.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LanguageVote:
    probs: dict[str, float]  # probabilidades restritas e renormalizadas
    coverage: float  # massa total que o Whisper atribuiu aos candidatos (0..1)
    weight: float  # normalmente a duração do trecho em segundos
    top: str = ""  # idioma mais provável sem restrição (para avisos)


def restrict(all_probs: list[tuple[str, float]], candidates: tuple[str, ...]) -> LanguageVote:
    raw = {lang: 0.0 for lang in candidates}
    for lang, p in all_probs:
        if lang in raw:
            raw[lang] = float(p)
    total = sum(raw.values())
    if total <= 0:
        probs = {lang: 1.0 / len(candidates) for lang in candidates}
    else:
        probs = {lang: p / total for lang, p in raw.items()}
    top = all_probs[0][0] if all_probs else ""
    return LanguageVote(probs=probs, coverage=total, weight=1.0, top=top)


def decide(votes: list[LanguageVote], candidates: tuple[str, ...]) -> tuple[str, float, float]:
    """Combina votos ponderados. Retorna (idioma, confiança, cobertura média)."""
    if not votes:
        return candidates[0], 0.0, 0.0
    total_w = sum(v.weight for v in votes) or 1.0
    scores = {lang: sum(v.probs[lang] * v.weight for v in votes) / total_w for lang in candidates}
    lang = max(scores, key=scores.get)
    coverage = sum(v.coverage * v.weight for v in votes) / total_w
    return lang, scores[lang], coverage


def label_clips(
    votes: list[LanguageVote], durations: list[float], main: str,
    switch_prob: float = 0.85, min_duration: float = 2.0,
) -> list[str]:
    """Cada trecho fica no idioma principal, a menos que haja evidência forte de outro.

    Trechos curtos ("ok", "yes") ou ambíguos nunca trocam de idioma, o que evita
    alternâncias espúrias; trechos longos e claramente em outro idioma trocam, o que
    evita que o Whisper *traduza* a parte em inglês de uma reunião em português.
    """
    labels = []
    for vote, duration in zip(votes, durations):
        best = max(vote.probs, key=vote.probs.get)
        if best != main and vote.probs[best] >= switch_prob and duration >= min_duration:
            labels.append(best)
        else:
            labels.append(main)
    return labels
