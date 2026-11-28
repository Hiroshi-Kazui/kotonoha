# -*- coding: utf-8 -*-
"""文字誤り率（CER）。誤りを置換・脱落・挿入に分けて数える。"""
import re
import unicodedata

from rapidfuzz.distance import Levenshtein

# 比較から外す文字: 空白、句読点、括弧、記号類（長音「ー」は意味を持つので残す）
_DROP = re.compile(r"[\s、。，,．.・？?！!「」『』（）()\[\]【】〈〉《》\"'“”‘’…―〜~：:；;]")


def normalize(text):
    """表記ゆれ（全角半角など）をそろえ、句読点・空白・括弧を取り除く。"""
    return _DROP.sub("", unicodedata.normalize("NFKC", text))


def cer(ref, hyp):
    """ref（原稿）と hyp（文字起こし）を比べ、誤り率と内訳を返す。"""
    r, h = normalize(ref), normalize(hyp)
    counts = {"replace": 0, "delete": 0, "insert": 0}
    for op in Levenshtein.editops(r, h):
        counts[op.tag] += 1
    errors = sum(counts.values())
    return {
        "ref_chars": len(r),
        "hyp_chars": len(h),
        "errors": errors,
        "sub": counts["replace"],
        "del": counts["delete"],
        "ins": counts["insert"],
        "cer": errors / len(r) if r else 0.0,
    }


def total(results):
    """複数音声の結果を、文字数で重み付けして合算する。"""
    keys = ("ref_chars", "hyp_chars", "errors", "sub", "del", "ins")
    out = {k: sum(r[k] for r in results) for k in keys}
    out["cer"] = out["errors"] / out["ref_chars"] if out["ref_chars"] else 0.0
    return out
