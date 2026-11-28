from eval.metrics import cer, normalize, total


def test_normalize_drops_punctuation_and_unifies_width():
    assert normalize("神は、全能！ （ＡＢＣ）。") == "神は全能ABC"
    assert normalize("エホバー") == "エホバー"


def test_cer_counts_each_error_type():
    # 原稿7文字: 置換1（ホ→ハ）、脱落1（は）、挿入1（ね）
    r = cer("エホバは神です", "エハバ神ですね")
    assert r["ref_chars"] == 7
    assert (r["sub"], r["del"], r["ins"]) == (1, 1, 1)
    assert abs(r["cer"] - 3 / 7) < 1e-9


def test_cer_perfect_and_empty():
    assert cer("同じ文。", "同じ文")["cer"] == 0.0
    assert cer("", "")["cer"] == 0.0
    assert cer("あいう", "")["del"] == 3


def test_total_is_weighted_by_length():
    a = cer("あいうえお", "あいうえお")       # 0/5
    b = cer("かきくけこ" * 3, "")             # 15/15
    t = total([a, b])
    assert t["ref_chars"] == 20 and t["errors"] == 15
    assert abs(t["cer"] - 0.75) < 1e-9
