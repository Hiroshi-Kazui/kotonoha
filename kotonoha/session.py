# -*- coding: utf-8 -*-
"""開始から終了まで: 録音を声の途切れ目で区切り、文字にして、画面とファイルへ渡す。"""
import os
import threading
from datetime import datetime, timedelta

from .audio import TARGET_SR, Recorder
from .segmenter import PauseSegmenter

POLL_SEC = 0.5  # 録音を取り出す間隔


class Session:
    def __init__(self, transcriber, out_dir, on_text, on_error, max_sec=30):
        self._transcriber = transcriber
        self._out_dir = out_dir
        self._on_text = on_text
        self._on_error = on_error
        self._segmenter = PauseSegmenter(max_sec=max_sec)
        self._stop = threading.Event()
        self._thread = None
        self._recorder = Recorder()
        self._started = None
        self.path = None

    @property
    def device_names(self):
        return self._recorder.device_names

    def start(self):
        self._out_dir.mkdir(parents=True, exist_ok=True)
        self._started = datetime.now()
        self.path = self._out_dir / (self._started.strftime("%Y%m%d-%H%M%S") + ".txt")
        self._recorder.start()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        """録音を止め、残りの分を文字にしてから戻る。"""
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def _run(self):
        try:
            while not self._stop.wait(POLL_SEC):
                for offset, chunk in self._segmenter.feed(self._recorder.read()):
                    self._process(offset, chunk)
            chunks = self._segmenter.feed(self._recorder.read())
            self._recorder.stop()
            for offset, chunk in chunks + self._segmenter.flush():
                if len(chunk) >= TARGET_SR:
                    self._process(offset, chunk)
        except Exception as e:
            self._on_error(f"{type(e).__name__}: {e}")
        finally:
            self._recorder.stop()

    def _process(self, offset, audio):
        text = self._transcriber.transcribe(audio)
        if not text:
            return
        when = self._started + timedelta(seconds=offset / TARGET_SR)
        line = f"[{when:%H:%M:%S}] {text}"
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())
        self._on_text(line)
