# -*- coding: utf-8 -*-
"""録音: PC から出る音（WASAPI ループバック）とマイクを同時に録り、16kHz モノラルに混ぜる。"""
import queue

import numpy as np

TARGET_SR = 16000
SILENCE_PEAK = 0.01


def to_mono_16k(data, sr):
    """(frames, channels) または (frames,) の配列を 16kHz モノラル float32 にする。"""
    from scipy.signal import resample_poly

    data = np.asarray(data, dtype=np.float32)
    if data.ndim == 2:
        data = data.mean(axis=1)
    if sr != TARGET_SR and len(data):
        g = np.gcd(int(sr), TARGET_SR)
        data = resample_poly(data, TARGET_SR // g, int(sr) // g).astype(np.float32)
    return data


def mix(a, b):
    """長さの違う2つの音声を、短い側を無音で埋めて足し合わせる。"""
    n = max(len(a), len(b))
    out = np.zeros(n, dtype=np.float32)
    out[:len(a)] += a
    out[:len(b)] += b
    return np.clip(out, -1.0, 1.0)


def is_silent(audio):
    return len(audio) == 0 or float(np.abs(audio).max()) < SILENCE_PEAK


class _Input:
    """1つの録音機器。届いたデータを待ち行列に積み、取り出すときに 16kHz モノラルにする。"""

    def __init__(self, p, dev):
        import pyaudiowpatch as pyaudio

        self.name = dev["name"]
        self.sr = int(dev["defaultSampleRate"])
        self.ch = int(dev["maxInputChannels"])
        self._q = queue.Queue()

        def callback(in_data, frame_count, time_info, status):
            self._q.put(in_data)
            return (None, pyaudio.paContinue)

        self._stream = p.open(
            format=pyaudio.paInt16,
            channels=self.ch,
            rate=self.sr,
            input=True,
            input_device_index=dev["index"],
            frames_per_buffer=self.sr // 10,
            stream_callback=callback,
        )

    def drain(self):
        parts = []
        while True:
            try:
                parts.append(self._q.get_nowait())
            except queue.Empty:
                break
        raw = b"".join(parts)
        if not raw:
            return np.zeros(0, dtype=np.float32)
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        return to_mono_16k(data.reshape(-1, self.ch), self.sr)

    def close(self):
        try:
            self._stream.stop_stream()
        finally:
            self._stream.close()


class Recorder:
    """スピーカーの音とマイクを同時に録る。read() で前回からの分を混ぜて返す。"""

    def __init__(self):
        self._p = None
        self._inputs = []

    def start(self):
        import pyaudiowpatch as pyaudio

        self._p = pyaudio.PyAudio()
        try:
            self._inputs.append(_Input(self._p, self._p.get_default_wasapi_loopback()))
            mic = self._default_wasapi_mic(pyaudio)
            if mic is not None:
                self._inputs.append(_Input(self._p, mic))
        except Exception:
            self.stop()
            raise

    def _default_wasapi_mic(self, pyaudio):
        # 既定のマイクは MME 経由で返ることがあるので、WASAPI 側の既定入力を使う
        api = self._p.get_host_api_info_by_type(pyaudio.paWASAPI)
        idx = api.get("defaultInputDevice", -1)
        if idx is None or idx < 0:
            return None
        return self._p.get_device_info_by_index(idx)

    @property
    def device_names(self):
        return [i.name for i in self._inputs]

    def read(self):
        out = np.zeros(0, dtype=np.float32)
        for i in self._inputs:
            out = mix(out, i.drain())
        return out

    def stop(self):
        for i in self._inputs:
            try:
                i.close()
            except Exception:
                pass
        self._inputs = []
        if self._p is not None:
            self._p.terminate()
            self._p = None
