# -*- coding: utf-8 -*-
"""Kotonoha: PC内処理（ローカル音声認識）の速度・精度テスト。

流れ:
  1. sample.wav が無ければ、PCで鳴っている音を60秒録音して sample.wav に保存する
  2. 音声を10秒ごとに区切り、内蔵GPUとCPUのそれぞれで文字起こしする
  3. 結果を result.json / result.txt に保存する

会議中の使い方（数秒ごとに区切って順に文字にする）を模した測り方にしている。
"""
import argparse
import json
import platform
import sys
import time
import traceback
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL_ID = "OpenVINO/whisper-large-v3-turbo-int8-ov"
MODEL_DIR = HERE / "models" / "whisper-large-v3-turbo-int8-ov"
SAMPLE = HERE / "sample.wav"
RESULT_JSON = HERE / "result.json"
RESULT_TXT = HERE / "result.txt"
TARGET_SR = 16000


def log(msg=""):
    print(msg, flush=True)


# ---------------------------------------------------------------- 音声

def to_mono_16k(data, sr):
    """(frames, channels) または (frames,) の配列を 16kHz モノラル float32 にする。"""
    from scipy.signal import resample_poly

    data = np.asarray(data, dtype=np.float32)
    if data.ndim == 2:
        data = data.mean(axis=1)
    if sr != TARGET_SR:
        g = np.gcd(int(sr), TARGET_SR)
        data = resample_poly(data, TARGET_SR // g, int(sr) // g).astype(np.float32)
    return data


def save_wav_16k(path, audio):
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(TARGET_SR)
        w.writeframes(pcm.tobytes())


def load_audio(path):
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return to_mono_16k(data, sr)


def record_loopback(seconds):
    """既定の再生デバイスで鳴っている音を録音する（WASAPIループバック）。"""
    import pyaudiowpatch as pyaudio

    frames = []
    with pyaudio.PyAudio() as p:
        dev = p.get_default_wasapi_loopback()
        sr = int(dev["defaultSampleRate"])
        ch = int(dev["maxInputChannels"])
        log(f"録音デバイス: {dev['name']} ({sr}Hz, {ch}ch)")

        def callback(in_data, frame_count, time_info, status):
            frames.append(in_data)
            return (None, pyaudio.paContinue)

        stream = p.open(
            format=pyaudio.paInt16,
            channels=ch,
            rate=sr,
            input=True,
            input_device_index=dev["index"],
            frames_per_buffer=sr // 10,
            stream_callback=callback,
        )
        try:
            start = time.time()
            last = -1
            while True:
                elapsed = time.time() - start
                if elapsed >= seconds:
                    break
                remain = int(seconds - elapsed)
                if remain != last and remain % 10 == 0:
                    log(f"  録音中... 残り約{remain}秒")
                    last = remain
                time.sleep(0.2)
        finally:
            stream.stop_stream()
            stream.close()

    raw = b"".join(frames)
    if not raw:
        raise RuntimeError(
            "音が録音できませんでした。PCで音声が再生されているか確認してください"
            "（何も鳴っていないと録音データが届きません）。"
        )
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    data = data.reshape(-1, ch)
    return to_mono_16k(data, sr)


# ---------------------------------------------------------------- モデル

def ensure_model():
    if (MODEL_DIR / "openvino_encoder_model.xml").exists():
        return
    from huggingface_hub import snapshot_download

    log(f"モデルをダウンロードします: {MODEL_ID}")
    log("（初回のみ。回線によっては数分かかります）")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_download(MODEL_ID, local_dir=str(MODEL_DIR))


def dir_size_mb(path):
    return round(sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e6, 1)


# ---------------------------------------------------------------- 計測

def split_chunks(audio, chunk_sec):
    n = int(chunk_sec * TARGET_SR)
    chunks = [audio[i:i + n] for i in range(0, len(audio), n)]
    # 末尾の1秒未満の端数は捨てる
    return [c for c in chunks if len(c) >= TARGET_SR]


def bench_device(device, chunks, chunk_sec):
    import openvino_genai

    res = {"device": device, "ok": False}
    try:
        t0 = time.perf_counter()
        pipe = openvino_genai.WhisperPipeline(str(MODEL_DIR), device)
        res["load_sec"] = round(time.perf_counter() - t0, 2)
        log(f"[{device}] モデル読み込み: {res['load_sec']}秒")

        def run(chunk):
            out = pipe.generate(chunk.tolist(), language="<|ja|>", task="transcribe")
            texts = getattr(out, "texts", None)
            return (texts[0] if texts else str(out)).strip()

        # 1回目は初期化を含んで遅いので、計測から外す
        t0 = time.perf_counter()
        run(chunks[0])
        res["warmup_sec"] = round(time.perf_counter() - t0, 2)

        times, texts = [], []
        for i, c in enumerate(chunks):
            t0 = time.perf_counter()
            text = run(c)
            dt = time.perf_counter() - t0
            times.append(round(dt, 3))
            texts.append(text)
            log(f"[{device}] {i + 1}/{len(chunks)} {dt:.2f}秒: {text}")

        audio_sec = sum(len(c) for c in chunks) / TARGET_SR
        total = sum(times)
        res.update(
            ok=True,
            chunk_sec=chunk_sec,
            chunks=len(chunks),
            audio_sec=round(audio_sec, 1),
            process_sec=round(total, 2),
            avg_sec_per_chunk=round(total / len(times), 3),
            max_sec_per_chunk=max(times),
            speed_x_realtime=round(audio_sec / total, 2) if total > 0 else None,
            times=times,
            text="".join(texts),
        )
    except Exception as e:  # GPUが使えない場合などもここに来る
        res["error"] = f"{type(e).__name__}: {e}"
        res["traceback"] = traceback.format_exc()
        log(f"[{device}] 失敗: {res['error']}")
    return res


def environment():
    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
    }
    try:
        import openvino as ov
        import openvino_genai

        core = ov.Core()
        env["openvino"] = ov.__version__
        env["openvino_genai"] = openvino_genai.__version__
        env["devices"] = {}
        for d in core.available_devices:
            try:
                env["devices"][d] = core.get_property(d, "FULL_DEVICE_NAME")
            except Exception:
                env["devices"][d] = "(名称取得不可)"
    except Exception as e:
        env["openvino_error"] = f"{type(e).__name__}: {e}"
    return env


def write_results(result):
    RESULT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["Kotonoha ローカル音声認識テスト結果", ""]
    for k, v in result["environment"].items():
        lines.append(f"{k}: {v}")
    lines.append(f"model: {result['model']} ({result.get('model_size_mb')} MB)")
    lines.append(f"音声: {result.get('audio_sec')}秒 / 区切り {result.get('chunk_sec')}秒")
    lines.append("")
    for r in result["runs"]:
        lines.append(f"=== {r['device']} ===")
        if r["ok"]:
            lines.append(f"読み込み {r['load_sec']}秒 / 初回 {r['warmup_sec']}秒")
            lines.append(
                f"{r['chunk_sec']}秒の音声1区切りあたり: 平均 {r['avg_sec_per_chunk']}秒, "
                f"最大 {r['max_sec_per_chunk']}秒"
            )
            lines.append(f"実時間の {r['speed_x_realtime']} 倍速")
            lines.append("文字起こし:")
            lines.append(r["text"])
        else:
            lines.append(f"失敗: {r['error']}")
        lines.append("")
    RESULT_TXT.write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record-sec", type=int, default=60)
    ap.add_argument("--chunk-sec", type=int, default=10)
    ap.add_argument("--devices", default="GPU,CPU")
    ap.add_argument("--no-prompt", action="store_true")
    args = ap.parse_args()

    result = {"model": MODEL_ID, "environment": environment(), "runs": []}
    try:
        ensure_model()
        result["model_size_mb"] = dir_size_mb(MODEL_DIR)

        if SAMPLE.exists():
            log(f"既存の {SAMPLE.name} を使います。")
            audio = load_audio(SAMPLE)
        else:
            log("")
            log("これからPCで鳴っている音を録音します。")
            log("日本語の音声（動画など、人が話しているもの）を再生してください。")
            if not args.no_prompt:
                input("再生を始めたら Enter を押してください > ")
            audio = record_loopback(args.record_sec)
            save_wav_16k(SAMPLE, audio)
            log(f"録音を {SAMPLE.name} に保存しました。")

        result["audio_sec"] = round(len(audio) / TARGET_SR, 1)
        result["audio_peak"] = round(float(np.abs(audio).max()), 4) if len(audio) else 0.0
        result["chunk_sec"] = args.chunk_sec
        chunks = split_chunks(audio, args.chunk_sec)
        if not chunks:
            raise RuntimeError("音声が短すぎます（1秒以上必要です）。")
        if result["audio_peak"] < 0.01:
            log("注意: 録音がほぼ無音です。結果は参考になりません。")

        for device in [d.strip() for d in args.devices.split(",") if d.strip()]:
            log("")
            result["runs"].append(bench_device(device, chunks, args.chunk_sec))
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        result["traceback"] = traceback.format_exc()
        log(f"エラー: {result['error']}")
    finally:
        write_results(result)
        log("")
        log(f"結果を保存しました: {RESULT_TXT}")

    return 1 if "error" in result else 0


if __name__ == "__main__":
    sys.exit(main())
