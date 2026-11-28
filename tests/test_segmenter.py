import numpy as np

from kotonoha.audio import TARGET_SR
from kotonoha.segmenter import PauseSegmenter
from kotonoha.transcriber import collapse_repeats


def tone(sec, amp=0.3):
    t = np.arange(int(sec * TARGET_SR)) / TARGET_SR
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def silence(sec):
    return np.zeros(int(sec * TARGET_SR), dtype=np.float32)


def feed_in_steps(seg, audio, step_sec=0.5):
    step = int(step_sec * TARGET_SR)
    out = []
    for i in range(0, len(audio), step):
        out += seg.feed(audio[i:i + step])
    return out + seg.flush()


def test_cuts_at_pause():
    # 声4秒 → 無音1秒 → 声4秒: 無音の中で1回切れる
    audio = np.concatenate([tone(4), silence(1), tone(4)])
    chunks = feed_in_steps(PauseSegmenter(), audio)
    assert len(chunks) == 2
    first_end = len(chunks[0][1]) / TARGET_SR
    assert 4.0 <= first_end <= 5.0
    assert sum(len(c) for _, c in chunks) == len(audio)  # 取りこぼしなし


def test_forces_cut_at_max_sec():
    # 途切れ目のない40秒: 最大30秒以内で切れる
    chunks = feed_in_steps(PauseSegmenter(max_sec=30), tone(40))
    assert all(len(c) <= 30 * TARGET_SR for _, c in chunks)
    assert sum(len(c) for _, c in chunks) == 40 * TARGET_SR


def test_offsets_are_continuous():
    audio = np.concatenate([tone(4), silence(1), tone(4), silence(1), tone(4)])
    chunks = feed_in_steps(PauseSegmenter(), audio)
    pos = 0
    for offset, c in chunks:
        assert offset == pos
        pos += len(c)


def test_collapse_repeats():
    # 「父の」×5 のあとに「父です」が続く
    assert collapse_repeats("それは父の父の父の父の父の父です") == "それは父の父です"
    assert collapse_repeats("愛愛にあふれた") == "愛愛にあふれた"  # 2回程度の繰り返しは残す
