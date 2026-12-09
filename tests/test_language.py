from transcritor.language import decide, label_clips, restrict

CANDS = ("pt", "en")


def vote(pt: float, en: float, weight: float = 10.0, **others):
    probs = sorted({"pt": pt, "en": en, **others}.items(), key=lambda kv: -kv[1])
    v = restrict(probs, CANDS)
    v.weight = weight
    return v


def test_restrict_ignores_other_languages():
    v = vote(0.30, 0.10, es=0.55)
    assert v.top == "es"
    assert abs(v.probs["pt"] - 0.75) < 1e-9
    assert abs(v.coverage - 0.40) < 1e-9


def test_decide_is_weighted_by_duration():
    lang, conf, _ = decide([vote(0.9, 0.1, weight=60), vote(0.1, 0.9, weight=10)], CANDS)
    assert lang == "pt"
    assert conf > 0.7


def test_label_clips_switches_only_on_strong_evidence():
    votes = [
        vote(0.99, 0.01, weight=25),  # pt
        vote(0.02, 0.98, weight=20),  # en, longo e claro -> troca
        vote(0.30, 0.70, weight=20),  # en, mas ambíguo -> fica pt
        vote(0.01, 0.99, weight=1.0),  # en claro, mas curto ("ok") -> fica pt
    ]
    labels = label_clips(votes, [v.weight for v in votes], "pt")
    assert labels == ["pt", "en", "pt", "pt"]
