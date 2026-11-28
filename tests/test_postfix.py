from eval.postfix import Entry, apply, fix_by_reading, fix_variants, load_dictionary, to_katakana

ENTRIES = [Entry("エホバ", "エホバ", ["絵幅", "エハバ", "エカバ"])]


def test_to_katakana():
    assert to_katakana("えほば") == "エホバ"


def test_fix_variants_replaces_known_errors():
    assert fix_variants("聖書には絵幅が、エカバは", ENTRIES) == "聖書にはエホバが、エホバは"


def test_fix_by_reading_catches_unseen_error():
    # 辞書に登録されていない誤り（読みが近い「エホパ」）も直す
    assert "エホバ" in fix_by_reading("それ以上にエホパはあなたを", ENTRIES, threshold=0.6)


def test_fix_by_reading_leaves_unrelated_words():
    text = "神は全能だから感情を持っていない"
    assert fix_by_reading(text, ENTRIES, threshold=0.8) == text


def test_apply_none_is_noop():
    assert apply("絵幅", ENTRIES, None) == "絵幅"


def test_load_dictionary(tmp_path):
    p = tmp_path / "d.tsv"
    p.write_text("# 表記\t読み\t誤認識\nエホバ\tえほば\t絵幅|エハバ\n\n贖い\tあがない\n", encoding="utf-8")
    d = load_dictionary(p)
    assert [(e.term, e.reading, e.variants) for e in d] == [
        ("エホバ", "エホバ", ["絵幅", "エハバ"]),
        ("贖い", "アガナイ", []),
    ]
