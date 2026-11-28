# -*- coding: utf-8 -*-
"""声の途切れ目で音声を区切る（録音しながら少しずつ渡す用）。

min_sec 以降で silence_sec 以上の無音があればその中央で切り、max_sec に達したら
それまでで最も静かな位置で切る。無音の判定は「直近 history_sec 秒の音の大きい部分（上位5%）
より rel_db 以上小さい」こと。評価（eval/results.jsonl の t03-pause30）で誤り率が最も下がった区切り方。
"""
from collections import deque

import numpy as np

from .audio import TARGET_SR

FRAME = TARGET_SR * 30 // 1000  # 30ms
FRAMES_PER_SEC = 1000 / 30


def frame_db(audio):
    k = len(audio) // FRAME
    if k == 0:
        return np.zeros(0)
    fr = audio[:k * FRAME].reshape(k, FRAME).astype(np.float64)
    return 20 * np.log10(np.sqrt((fr ** 2).mean(axis=1)) + 1e-10)


class PauseSegmenter:
    def __init__(self, max_sec=30, min_sec=3, silence_sec=0.5, rel_db=-35, history_sec=60):
        self.max_f = int(max_sec * FRAMES_PER_SEC)
        self.min_f = int(min_sec * FRAMES_PER_SEC)
        self.sil_f = max(1, int(silence_sec * FRAMES_PER_SEC))
        self.rel_db = rel_db
        self._history = deque(maxlen=int(history_sec * FRAMES_PER_SEC))
        self._buf = np.zeros(0, dtype=np.float32)
        self._emitted = 0  # これまでに切り出したサンプル数（区切りの開始位置に使う）

    def feed(self, audio):
        """音声を足し、切り出せた区切りを [(開始サンプル位置, 音声), ...] で返す。"""
        if len(audio):
            self._buf = np.concatenate([self._buf, audio.astype(np.float32)])
        out = []
        while True:
            cut = self._find_cut()
            if cut is None:
                break
            out.append(self._take(cut))
        return out

    def flush(self):
        """残りをすべて返す（録音終了時）。"""
        if len(self._buf) == 0:
            return []
        return [self._take(len(self._buf))]

    def _take(self, n):
        chunk = self._buf[:n]
        self._history.extend(frame_db(chunk))
        item = (self._emitted, chunk)
        self._emitted += n
        self._buf = self._buf[n:]
        return item

    def _find_cut(self):
        db = frame_db(self._buf)
        if len(db) <= self.min_f:
            return None
        loud = np.percentile(np.concatenate([np.fromiter(self._history, float), db]), 95)
        silent = db < loud + self.rel_db
        run = 0
        for f in range(min(len(db), self.max_f)):
            run = run + 1 if silent[f] else 0
            if run >= self.sil_f and f >= self.min_f:
                return (f - run // 2) * FRAME
        if len(db) >= self.max_f:
            return (self.min_f + int(np.argmin(db[self.min_f:self.max_f]))) * FRAME
        return None
