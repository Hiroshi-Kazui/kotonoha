# -*- coding: utf-8 -*-
"""用語辞書を使った文字起こし後の修正。

辞書 eval/dictionary.tsv は1行1語、タブ区切りで「正しい表記 / 読み（ひらがな） / 過去の誤認識（| 区切り、任意）」。
  例: エホバ<TAB>えほば<TAB>絵幅|エハバ|エカバ
'#' で始まる行と空行は無視する。
"""
from dataclasses import dataclass, field
from pathlib import Path

from rapidfuzz.distance import Levenshtein

DICTIONARY = Path(__file__).resolve().parent / "dictionary.tsv"


@dataclass
class Entry:
    term: str
    reading: str  # カタカナ
    variants: list = field(default_factory=list)


def to_katakana(s):
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in s)


def load_dictionary(path=DICTIONARY):
    entries = []
    if not Path(path).exists():
        return entries
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        cols = line.split("\t")
        term = cols[0].strip()
        reading = to_katakana(cols[1].strip()) if len(cols) > 1 else ""
        variants = [v.strip() for v in cols[2].split("|") if v.strip()] if len(cols) > 2 else []
        entries.append(Entry(term, reading, variants))
    return entries


def fix_variants(text, entries):
    """1段目: 登録済みの誤認識を正しい表記に置き換える（長いものから）。"""
    pairs = sorted(((v, e.term) for e in entries for v in e.variants), key=lambda p: -len(p[0]))
    for wrong, right in pairs:
        text = text.replace(wrong, right)
    return text


_tagger = None


def _tokens(text):
    """(表記, 読み) の並び。読みが取れない語は表記をそのまま読みとする。"""
    global _tagger
    if _tagger is None:
        import fugashi

        _tagger = fugashi.Tagger()
    out = []
    for w in _tagger(text):
        kana = getattr(w.feature, "kana", None)
        out.append((w.surface, to_katakana(kana) if kana and kana != "*" else to_katakana(w.surface)))
    return out


def fix_by_reading(text, entries, threshold=0.8, max_tokens=4):
    """2段目: 読みが辞書の読みに近い語の並びを、正しい表記に置き換える。

    threshold は読みの近さ（0〜1、1 が完全一致）。数語までの連続を候補にする。
    """
    targets = [e for e in entries if e.reading]
    if not targets or not text:
        return text
    toks = _tokens(text)
    out, i = [], 0
    while i < len(toks):
        best = None  # (近さ, 語数, 表記)
        for n in range(1, max_tokens + 1):
            if i + n > len(toks):
                break
            surface = "".join(t[0] for t in toks[i:i + n])
            reading = "".join(t[1] for t in toks[i:i + n])
            for e in targets:
                if surface == e.term:
                    continue
                if abs(len(reading) - len(e.reading)) > 1:
                    continue
                sim = Levenshtein.normalized_similarity(reading, e.reading)
                if sim >= threshold and (best is None or sim > best[0]):
                    best = (sim, n, e.term)
        if best:
            out.append(best[2])
            i += best[1]
        else:
            out.append(toks[i][0])
            i += 1
    return "".join(out)


def apply(text, entries, cfg):
    """cfg 例: {"variants": true, "reading": {"threshold": 0.8}}。None なら何もしない。"""
    if not cfg or not entries:
        return text
    if cfg.get("variants", True):
        text = fix_variants(text, entries)
    if cfg.get("reading"):
        r = cfg["reading"]
        text = fix_by_reading(text, entries, r.get("threshold", 0.8), r.get("max_tokens", 4))
    return text
