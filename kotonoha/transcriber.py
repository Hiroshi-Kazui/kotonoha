# -*- coding: utf-8 -*-
"""Whisper モデル（OpenVINO）の読み込みと文字起こし。"""
import re
from pathlib import Path

import numpy as np

from .audio import TARGET_SR, is_silent

ROOT = Path(__file__).resolve().parent.parent
MODEL_ID = "OpenVINO/whisper-large-v3-turbo-int8-ov"
MODEL_DIR = ROOT / "models" / "whisper-large-v3-turbo-int8-ov"
REPETITION_PENALTY = 1.1


def collapse_repeats(text):
    """1〜10文字の同じ並びが4回以上続いたら1回にする（「父の父の父の…」のような誤作動の後始末）。"""
    return re.sub(r"(.{1,10}?)\1{3,}", r"\1", text)


def ensure_model():
    if (MODEL_DIR / "openvino_encoder_model.xml").exists():
        return
    from huggingface_hub import snapshot_download

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_download(MODEL_ID, local_dir=str(MODEL_DIR))


class Transcriber:
    """GPU で読み込み、失敗したら CPU に切り替える。"""

    def __init__(self, devices=("GPU", "CPU")):
        import openvino_genai

        ensure_model()
        errors = []
        for device in devices:
            try:
                self._pipe = openvino_genai.WhisperPipeline(str(MODEL_DIR), device)
                self.device = device
                break
            except Exception as e:
                errors.append(f"{device}: {type(e).__name__}: {e}")
        else:
            raise RuntimeError("モデルを読み込めませんでした。\n" + "\n".join(errors))
        self._config = self._pipe.get_generation_config()
        self._config.language = "<|ja|>"
        self._config.task = "transcribe"
        # 同じ言葉を出し続ける誤作動を抑える。1.2 以上では通常の文字起こしも全区切りで変わったため、
        # 変化の小さい 1.1 にしている（no_repeat_ngram_size は Whisper では効かなかった）
        self._config.repetition_penalty = REPETITION_PENALTY
        # 1回目は初期化を含んで遅いので、起動時に済ませておく
        self._generate(np.zeros(TARGET_SR, dtype=np.float32))

    def _generate(self, audio):
        out = self._pipe.generate(audio.tolist(), self._config)
        texts = getattr(out, "texts", None)
        return (texts[0] if texts else str(out)).strip()

    def transcribe(self, audio):
        """ほぼ無音なら空文字を返す（無音を渡すと存在しない文章が出ることがあるため）。"""
        if is_silent(audio):
            return ""
        return collapse_repeats(self._generate(audio))
