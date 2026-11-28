# -*- coding: utf-8 -*-
"""開始から終了まで: 一定間隔で録音を取り出し、文字にして、画面とファイルへ渡す。"""
import os
import threading
from datetime import datetime

from .audio import TARGET_SR, Recorder


class Session:
    def __init__(self, transcriber, out_dir, on_text, on_error, chunk_sec=10):
        self._transcriber = transcriber
        self._out_dir = out_dir
        self._on_text = on_text
        self._on_error = on_error
        self._chunk_sec = chunk_sec
        self._stop = threading.Event()
        self._thread = None
        self._recorder = Recorder()
        self.path = None

    @property
    def device_names(self):
        return self._recorder.device_names

    def start(self):
        self._out_dir.mkdir(parents=True, exist_ok=True)
        self.path = self._out_dir / (datetime.now().strftime("%Y%m%d-%H%M%S") + ".txt")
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
            while True:
                chunk_start = datetime.now()
                stopping = self._stop.wait(self._chunk_sec)
                audio = self._recorder.read()
                if stopping:
                    self._recorder.stop()
                    if len(audio) >= TARGET_SR:
                        self._process(chunk_start, audio)
                    break
                self._process(chunk_start, audio)
        except Exception as e:
            self._on_error(f"{type(e).__name__}: {e}")
        finally:
            self._recorder.stop()

    def _process(self, when, audio):
        text = self._transcriber.transcribe(audio)
        if not text:
            return
        line = f"[{when:%H:%M:%S}] {text}"
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())
        self._on_text(line)
