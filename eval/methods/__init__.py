"""文字起こし方法の部品。各モジュールは build(params, terms) -> Method を持つ。

Method は transcribe(audio16k) -> (text, segment_stats) と mode（"realtime" か "batch"）を持つ。
"""
import importlib


def build(name, params, terms):
    return importlib.import_module(f"eval.methods.{name}").build(params, terms)
