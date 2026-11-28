# -*- coding: utf-8 -*-
"""OpenVINO の Whisper で文字起こしする方法。

params の例:
  {"model": "whisper-large-v3-turbo-int8-ov", "device": "GPU",
   "segment": {"type": "fixed", "sec": 10},
   "repetition_penalty": 1.1, "prompt": null, "collapse_repeats": false}

segment.type: fixed（固定長） / overlap（前後を重ねる） / pause（声の途切れ目、最大 max_sec） / none（区切らず一括）
prompt: null / "initial_prompt" / "hotwords"（辞書の表記を渡す）
"""
import re
import time

import numpy as np

from kotonoha.audio import TARGET_SR, is_silent
from kotonoha.transcriber import ROOT

from .. import segment as seg

MODELS = ROOT / "models"


def _collapse(text):
    # 1〜10文字の同じ並びが4回以上続いたら1回にする
    return re.sub(r"(.{1,10}?)\1{3,}", r"\1", text)


def _merge_overlap(prev, cur, max_k=40):
    """重ねて切った区切りの文字起こしを、重複部分を除いてつなぐ。"""
    for k in range(min(max_k, len(prev), len(cur)), 1, -1):
        if prev[-k:] == cur[:k]:
            return prev + cur[k:]
    return prev + cur


class WhisperOV:
    def __init__(self, params, terms):
        import openvino_genai

        self.params = params
        model_dir = MODELS / params.get("model", "whisper-large-v3-turbo-int8-ov")
        self.pipe = openvino_genai.WhisperPipeline(str(model_dir), params.get("device", "GPU"))
        cfg = self.pipe.get_generation_config()
        cfg.language = params.get("language", "<|ja|>")
        cfg.task = "transcribe"
        if "repetition_penalty" in params:
            cfg.repetition_penalty = float(params["repetition_penalty"])
        prompt = params.get("prompt")
        if prompt and terms:
            joined = "、".join(terms)
            if prompt == "initial_prompt":
                cfg.initial_prompt = joined
            elif prompt == "hotwords":
                cfg.hotwords = joined
            else:
                raise ValueError(f"prompt の指定が不明です: {prompt}")
        self.cfg = cfg
        self.seg = params.get("segment", {"type": "fixed", "sec": 10})
        self.mode = "batch" if self.seg["type"] == "none" else "realtime"

    def _generate(self, audio):
        out = self.pipe.generate(audio.tolist(), self.cfg)
        texts = getattr(out, "texts", None)
        return (texts[0] if texts else str(out)).strip()

    def _cuts(self, n, audio):
        s = self.seg
        t = s["type"]
        if t == "fixed":
            return seg.fixed(n, s.get("sec", 10))
        if t == "overlap":
            return seg.overlap(n, s.get("sec", 10), s.get("overlap", 2))
        if t == "pause":
            return seg.pause(audio, s.get("max_sec", 30), s.get("min_sec", 3),
                             s.get("silence_sec", 0.5), s.get("rel_db", -35))
        if t == "none":
            return [(0, n)]
        raise ValueError(f"segment.type が不明です: {t}")

    def transcribe(self, audio):
        # 初回は初期化を含んで遅いので、計測の前に済ませる
        self._generate(np.zeros(TARGET_SR, dtype=np.float32))
        text = ""
        stats = []
        for a, b in self._cuts(len(audio), audio):
            chunk = audio[a:b]
            if len(chunk) < TARGET_SR // 2 or is_silent(chunk):
                continue
            t0 = time.perf_counter()
            piece = self._generate(chunk)
            dt = time.perf_counter() - t0
            stats.append({"sec": round((b - a) / TARGET_SR, 2), "proc": round(dt, 3)})
            if self.params.get("collapse_repeats"):
                piece = _collapse(piece)
            if self.seg["type"] == "overlap":
                text = _merge_overlap(text, piece)
            else:
                text += piece
        return text, stats


def build(params, terms):
    return WhisperOV(params, terms)
