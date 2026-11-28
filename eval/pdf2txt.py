# -*- coding: utf-8 -*-
"""PDF の原稿から文字を取り出し、同じ名前の .txt に保存する。

使い方: python -m eval.pdf2txt eval/data/dev/名前.pdf [--force]

PDF には見出し・ページ番号・ふりがな・読み上げない参照などが混ざることがあるので、
できた .txt は評価の前に目で確かめ、読み上げていない部分は削っておく。評価は .txt を正解として使う。
"""
import argparse
import sys
from pathlib import Path


def extract(pdf_path):
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    return "\n".join((page.extract_text() or "").strip() for page in reader.pages).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", nargs="+")
    ap.add_argument("--force", action="store_true", help="既存の .txt を上書きする")
    args = ap.parse_args()
    code = 0
    for p in map(Path, args.pdf):
        out = p.with_suffix(".txt")
        if out.exists() and not args.force:
            print(f"スキップ（既にあります）: {out}")
            continue
        text = extract(p)
        if not text:
            print(f"文字を取り出せませんでした（画像の PDF の可能性）: {p}")
            code = 1
            continue
        out.write_text(text + "\n", encoding="utf-8")
        print(f"{out}（{len(text)}文字）")
    return code


if __name__ == "__main__":
    sys.exit(main())
