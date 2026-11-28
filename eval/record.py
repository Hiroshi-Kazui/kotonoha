# -*- coding: utf-8 -*-
"""評価用の音声を、アプリと同じ録り方（PC の音＋マイク、16kHz モノラル）で録る。

使い方: python -m eval.record dev/名前   → eval/data/dev/名前.wav
Enter を押すと録音を止めて保存する。手元に mp3 などの音声がある場合は、これを使わず直接置いてよい。
"""
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np

from kotonoha.audio import TARGET_SR, Recorder

DATA = Path(__file__).resolve().parent / "data"


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    out = DATA / (sys.argv[1] + ".wav")
    if out.exists():
        print(f"既にあります（上書きしません）: {out}")
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)

    rec = Recorder()
    rec.start()
    print(f"録音中: {' + '.join(rec.device_names)}")
    print("Enter で終了します。")
    stop = threading.Event()
    threading.Thread(target=lambda: (input(), stop.set()), daemon=True).start()
    parts = []
    start = time.time()
    try:
        while not stop.wait(1.0):
            parts.append(rec.read())
            print(f"\r  {int(time.time() - start)}秒", end="", flush=True)
        parts.append(rec.read())
    finally:
        rec.stop()
    audio = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(TARGET_SR)
        w.writeframes(pcm.tobytes())
    print(f"\n保存しました: {out}（{len(audio) / TARGET_SR:.1f}秒）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
