# -*- coding: utf-8 -*-
"""1回の試行: 設定ファイルの方法で評価用音声を文字起こしし、誤り率と速さを記録する。

使い方: python -m eval.run eval/configs/名前.json [--split dev|holdout]

設定ファイル:
  {"name": "...", "hypothesis": "この試行の狙い",
   "method": "whisper_ov", "params": {...},
   "postfix": null または {"variants": true, "reading": {"threshold": 0.8}}}
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from kotonoha.audio import TARGET_SR, to_mono_16k

from . import metrics, postfix
from .methods import build

EVAL = Path(__file__).resolve().parent
DATA = EVAL / "data"
RUNS = EVAL / "runs"
LEDGER = EVAL / "results.jsonl"
AUDIO_EXT = (".mp3", ".wav", ".flac")
BATCH_MAX_RTF = 0.25  # 一括方式: 処理時間が音声の長さの 1/4 以下
REALTIME_MAX_SEG = 30  # リアルタイム方式: 表示の遅れは最大30秒


def load_pairs(split, data=DATA):
    d = data / split
    pairs = []
    for a in sorted(p for p in d.glob("*") if p.suffix.lower() in AUDIO_EXT):
        ref = a.with_suffix(".txt")
        if not ref.exists():
            hint = "（python -m eval.pdf2txt で PDF から作れます）" if a.with_suffix(".pdf").exists() else ""
            raise SystemExit(f"原稿の .txt がありません: {ref}{hint}")
        pairs.append((a, ref))
    if not pairs:
        raise SystemExit(f"評価用の音声がありません: {d}")
    return pairs


def load_audio(path):
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return to_mono_16k(data, sr)


def git_rev():
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, cwd=EVAL).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "eval", "kotonoha"],
                               capture_output=True, text=True, cwd=EVAL).stdout.strip()
        return rev + ("+変更あり" if dirty else "")
    except Exception:
        return None


def speed_check(mode, audio_sec, segs):
    proc = sum(s["proc"] for s in segs)
    out = {"audio_sec": round(audio_sec, 1), "proc_sec": round(proc, 2),
           "rtf": round(proc / audio_sec, 4) if audio_sec else None}
    if mode == "batch":
        out["ok"] = out["rtf"] is not None and out["rtf"] <= BATCH_MAX_RTF
    else:
        out["max_seg_sec"] = max((s["sec"] for s in segs), default=0)
        out["max_proc_ratio"] = round(max((s["proc"] / s["sec"] for s in segs if s["sec"]), default=0), 3)
        out["ok"] = out["max_proc_ratio"] < 1 and out["max_seg_sec"] <= REALTIME_MAX_SEG
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--split", default="dev", choices=["dev", "holdout"])
    ap.add_argument("--data-dir", help="評価データの場所を差し替える（動作確認用）。指定時は記録ファイルに残さない")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    pairs = load_pairs(args.split, Path(args.data_dir) if args.data_dir else DATA)
    entries = postfix.load_dictionary()
    terms = [e.term for e in entries]

    run_id = f"{datetime.now():%Y%m%d-%H%M%S}-{cfg['name']}"
    out_dir = RUNS / run_id
    out_dir.mkdir(parents=True)

    method = build(cfg["method"], cfg.get("params", {}), terms)
    files, all_segs, audio_total = [], [], 0.0
    for audio_path, ref_path in pairs:
        audio = load_audio(audio_path)
        sec = len(audio) / TARGET_SR
        raw, segs = method.transcribe(audio)
        hyp = postfix.apply(raw, entries, cfg.get("postfix"))
        (out_dir / f"{audio_path.stem}.raw.txt").write_text(raw, encoding="utf-8")
        (out_dir / f"{audio_path.stem}.hyp.txt").write_text(hyp, encoding="utf-8")
        ref = ref_path.read_text(encoding="utf-8")
        r = metrics.cer(ref, hyp)
        r["cer_before_postfix"] = metrics.cer(ref, raw)["cer"]
        r["speed"] = speed_check(method.mode, sec, segs)
        files.append({"file": audio_path.stem, **r})
        all_segs += segs
        audio_total += sec
        print(f"{audio_path.stem}: 誤り率 {r['cer']:.2%}（後処理前 {r['cer_before_postfix']:.2%}） "
              f"置換{r['sub']} 脱落{r['del']} 挿入{r['ins']} / 原稿{r['ref_chars']}文字 / "
              f"処理 {r['speed']['proc_sec']}秒（音声 {r['speed']['audio_sec']}秒）")

    tot = metrics.total(files)
    record = {
        "run_id": run_id,
        "time": datetime.now().isoformat(timespec="seconds"),
        "split": args.split,
        "name": cfg["name"],
        "hypothesis": cfg.get("hypothesis"),
        "mode": method.mode,
        "config": cfg,
        "dictionary_terms": len(entries),
        "total": tot,
        "speed": speed_check(method.mode, audio_total, all_segs),
        "files": [{k: f[k] for k in ("file", "cer", "cer_before_postfix", "sub", "del", "ins", "ref_chars")}
                  for f in files],
        "git": git_rev(),
    }
    (out_dir / "result.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    if not args.data_dir:
        with open(LEDGER, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    s = record["speed"]
    print(f"\n[{run_id}] 全体の誤り率 {tot['cer']:.2%}（置換{tot['sub']} 脱落{tot['del']} 挿入{tot['ins']}）"
          f" / 方式 {method.mode} / 速さの条件 {'OK' if s['ok'] else 'NG'}（処理時間/音声 {s['rtf']}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
