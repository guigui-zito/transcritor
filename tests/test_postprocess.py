from transcritor.postprocess import (
    Segment,
    Word,
    build_cues,
    clean_segments,
    compression_ratio,
    lacks_punctuation,
    missing_speech,
    paragraphs,
    repetition_keep_mask,
    snap_to_silences,
    split_sentences,
)


def words_from(text: str, start: float = 0.0, step: float = 0.4) -> list[Word]:
    out = []
    t = start
    for token in text.split():
        out.append(Word(t, t + step * 0.8, " " + token, 0.95))
        t += step
    return out


def seg_from(text: str, start: float = 0.0, **kw) -> Segment:
    words = words_from(text, start)
    return Segment(words[0].start, words[-1].end, " " + text, words, **kw)


def test_compression_ratio_detects_loops():
    assert compression_ratio("Hoje vamos falar sobre os resultados do trimestre.") < 2.0
    assert compression_ratio("e aí " * 60) > 2.4


def test_repetition_mask_collapses_loops_only():
    tokens = ["Obrigado."] * 10
    assert sum(repetition_keep_mask(tokens)) == 1
    real = "não, não, não, eu não fui".split()
    assert all(repetition_keep_mask(real))
    phrase = ("eu acho que " * 6 + "sim").split()
    kept = [t for t, k in zip(phrase, repetition_keep_mask(phrase)) if k]
    assert kept == ["eu", "acho", "que", "sim"]


def test_clean_drops_credit_hallucinations():
    segs = [
        seg_from("Bom dia a todos."),
        seg_from("Legendas pela comunidade Amara.org", start=5),
    ]
    cleaned = clean_segments(segs)
    assert [s.text for s in cleaned] == ["Bom dia a todos."]


def test_suspect_phrases_need_low_confidence():
    unsure = seg_from("Thank you.", avg_logprob=-0.7, no_speech_prob=0.35)
    sure = seg_from("Obrigado.", avg_logprob=-0.2, no_speech_prob=0.01)
    assert clean_segments([unsure]) == []
    assert [s.text for s in clean_segments([sure])] == ["Obrigado."]


def test_clean_limits_repeated_segments():
    segs = [seg_from("Ok.", start=i) for i in range(6)]
    assert len(clean_segments(segs)) == 2


def test_clean_collapses_loop_inside_segment():
    seg = seg_from("vamos " * 12 + "começar")
    (cleaned,) = clean_segments([seg])
    assert cleaned.text == "vamos começar"
    assert [w.text.strip() for w in cleaned.words] == ["vamos", "começar"]


def test_lacks_punctuation():
    assert lacks_punctuation("nessa noite houve uma pequena festa noturna nos jardins do palácio pelas avenidas de areia")
    assert not lacks_punctuation("Nessa noite, houve uma pequena festa noturna nos jardins do palácio. Pelas avenidas")
    assert not lacks_punctuation("sim claro")  # curto demais para julgar


def test_snap_fixes_word_stretched_over_pause():
    # "palácio" termina de verdade em 2.0, mas o alinhamento o esticou até 3.5
    words = [Word(1.0, 1.5, " nos", 0.9), Word(1.5, 3.5, " palácio.", 0.9), Word(3.5, 4.0, " Pelas", 0.9)]
    seg = Segment(1.0, 4.0, " nos palácio. Pelas", words)
    snap_to_silences([seg], [(2.0, 3.4)])
    assert words[1].end == 2.0
    assert words[2].start == 3.5  # fora do silêncio, não muda


def test_snap_moves_early_word_after_pause():
    words = [Word(5.0, 5.6, " LibriVox.", 0.9), Word(6.4, 7.2, " Todas", 0.9)]
    seg = Segment(5.0, 7.2, "", words)
    snap_to_silences([seg], [(6.6, 7.0)])
    assert words[1].start == 7.0
    assert seg.start == 5.0 and seg.end == 7.2


def test_split_sentences_on_punctuation_pause_and_language():
    seg1 = Segment(0, 3, "", words_from("Olá pessoal. Tudo bem com vocês", 0.0), language="pt")
    seg2 = Segment(10, 12, "", words_from("Good morning everyone.", 10.0), language="en")
    sentences = split_sentences([seg1, seg2])
    assert [s.text for s in sentences] == ["Olá pessoal.", "Tudo bem com vocês", "Good morning everyone."]
    assert sentences[2].language == "en"


def test_split_keeps_segments_without_words():
    seg = Segment(0, 2, "Sem palavras.", [], language="pt")
    assert split_sentences([seg]) == [seg]


def test_cues_are_readable_and_non_overlapping():
    text = " ".join(["palavra"] * 60) + "."
    cues = build_cues([seg_from(text)])
    assert len(cues) > 1
    for cue in cues:
        lines = cue.text.split("\n")
        assert len(lines) <= 2
        assert all(len(line) <= 50 for line in lines)
        assert cue.end - cue.start <= 7.5
    for a, b in zip(cues, cues[1:]):
        assert a.end <= b.start


def test_cues_break_at_pauses():
    words = words_from("primeira parte da frase", 0.0) + words_from("segunda parte depois", 3.0)
    cues = build_cues([Segment(0, 5, "", words)])
    assert [c.text for c in cues] == ["primeira parte da frase", "segunda parte depois"]


def test_paragraphs_break_on_long_gaps():
    s1 = Segment(0, 2, "Primeira frase.", language="pt")
    s2 = Segment(2.2, 4, "Segunda frase.", language="pt")
    s3 = Segment(10, 12, "Novo assunto.", language="pt")
    assert paragraphs([s1, s2, s3]) == ["Primeira frase. Segunda frase.", "Novo assunto."]


def test_missing_speech_flags_long_clip_with_almost_no_text():
    # 25 s de fala em PT + uma frase em EN viraram só a frase traduzida
    assert missing_speech("Agora uma parte curta em inglês.", 28.5)


def test_missing_speech_accepts_normal_and_slow_speech():
    assert not missing_speech(" ".join(["palavra"] * 40), 28.5)
    assert not missing_speech(" ".join(["palavra"] * 20), 28.5)


def test_missing_speech_ignores_short_clips():
    assert not missing_speech("Ok.", 3.0)
