import numpy as np

from kotonoha.audio import TARGET_SR, is_silent, mix, to_mono_16k


def test_mix_pads_shorter_with_silence():
    a = np.full(4, 0.2, dtype=np.float32)
    b = np.full(2, 0.1, dtype=np.float32)
    np.testing.assert_allclose(mix(a, b), [0.3, 0.3, 0.2, 0.2], rtol=1e-6)


def test_mix_clips_to_valid_range():
    a = np.array([0.8, -0.8], dtype=np.float32)
    np.testing.assert_allclose(mix(a, a), [1.0, -1.0])


def test_mix_with_empty_input():
    a = np.array([0.5], dtype=np.float32)
    np.testing.assert_allclose(mix(np.zeros(0, dtype=np.float32), a), [0.5])


def test_is_silent():
    assert is_silent(np.zeros(0, dtype=np.float32))
    assert is_silent(np.full(100, 0.005, dtype=np.float32))
    assert not is_silent(np.full(100, 0.05, dtype=np.float32))


def test_to_mono_16k_resamples_stereo_48k():
    stereo = np.zeros((48000, 2), dtype=np.float32)
    out = to_mono_16k(stereo, 48000)
    assert out.dtype == np.float32
    assert len(out) == TARGET_SR


def test_to_mono_16k_empty():
    assert len(to_mono_16k(np.zeros((0, 2), dtype=np.float32), 48000)) == 0
