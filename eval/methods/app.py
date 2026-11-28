# -*- coding: utf-8 -*-
"""アプリ本体と同じ処理の流れ（kotonoha の Transcriber と PauseSegmenter）を再現する方法。

録音を 0.5 秒ずつ渡す点も含めてアプリと同じにし、アプリに入れた変更の誤り率を測る。
params: {"max_sec": 30}
"""
import time

from kotonoha.audio import TARGET_SR
from kotonoha.segmenter import PauseSegmenter
from kotonoha.session import POLL_SEC
from kotonoha.transcriber import Transcriber


class AppPipeline:
    mode = "realtime"

    def __init__(self, params, terms):
        self.params = params
        self.tr = Transcriber(devices=("GPU",))

    def transcribe(self, audio):
        seg = PauseSegmenter(max_sec=self.params.get("max_sec", 30))
        step = int(POLL_SEC * TARGET_SR)
        chunks = []
        for i in range(0, len(audio), step):
            chunks += seg.feed(audio[i:i + step])
        chunks += seg.flush()
        text, stats = "", []
        for _, chunk in chunks:
            if len(chunk) < TARGET_SR:
                continue
            t0 = time.perf_counter()
            piece = self.tr.transcribe(chunk)
            stats.append({"sec": round(len(chunk) / TARGET_SR, 2), "proc": round(time.perf_counter() - t0, 3)})
            text += piece
        return text, stats


def build(params, terms):
    return AppPipeline(params, terms)
