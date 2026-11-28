# -*- coding: utf-8 -*-
"""音声の区切り方。どれも (開始, 終了) のサンプル位置の一覧を返す。"""
import numpy as np

from kotonoha.audio import TARGET_SR

FRAME = TARGET_SR * 30 // 1000  # 30ms


def fixed(n, sec):
    step = int(sec * TARGET_SR)
    return [(i, min(i + step, n)) for i in range(0, n, step)]


def overlap(n, sec, overlap_sec):
    """前の区切りと overlap_sec 秒ずつ重ねて切る。"""
    step = int((sec - overlap_sec) * TARGET_SR)
    size = int(sec * TARGET_SR)
    out = []
    for i in range(0, n, step):
        out.append((i, min(i + size, n)))
        if i + size >= n:
            break
    return out


def frame_db(audio):
    """30ms ごとの音量（dBFS）。"""
    k = len(audio) // FRAME
    if k == 0:
        return np.zeros(0)
    fr = audio[:k * FRAME].reshape(k, FRAME)
    rms = np.sqrt((fr.astype(np.float64) ** 2).mean(axis=1)) + 1e-10
    return 20 * np.log10(rms)


def pause(audio, max_sec=30, min_sec=3, silence_sec=0.5, rel_db=-35):
    """声の途切れ目で切る。min_sec 以降で silence_sec 以上の無音があればその中央で切り、
    max_sec に達したら、それまでで最も静かな位置で切る。

    無音の判定は「音の大きい部分（上位5%）より rel_db 以上小さい」こと。
    評価では全体から基準を決めるが、本番では直近の音声から決める想定。
    """
    db = frame_db(audio)
    n_frames = len(db)
    if n_frames == 0:
        return [(0, len(audio))] if len(audio) else []
    loud = np.percentile(db, 95)
    silent = db < loud + rel_db
    max_f = int(max_sec * 1000 / 30)
    min_f = int(min_sec * 1000 / 30)
    sil_f = max(1, int(silence_sec * 1000 / 30))

    cuts, start = [], 0
    while start < n_frames:
        end = None
        run = 0
        limit = min(start + max_f, n_frames)
        for f in range(start, limit):
            run = run + 1 if silent[f] else 0
            if run >= sil_f and f - start >= min_f:
                end = f - run // 2
                break
        if end is None:
            if limit >= n_frames:
                end = n_frames
            else:
                lo = start + min_f
                end = lo + int(np.argmin(db[lo:limit]))
        cuts.append((start * FRAME, min(end * FRAME, len(audio))))
        start = end
    if cuts:
        cuts[-1] = (cuts[-1][0], len(audio))
    return cuts
