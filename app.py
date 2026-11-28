# -*- coding: utf-8 -*-
"""Kotonoha ver1: 開始・終了ボタンで、PC の音とマイクの声をその場で文字起こしする。"""
import os
import queue
import threading
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import messagebox, scrolledtext

from kotonoha.session import Session
from kotonoha.transcriber import Transcriber

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "transcripts"
FONT = ("Yu Gothic UI", 11)


class App:
    def __init__(self, root):
        self.root = root
        self.transcriber = None
        self.session = None
        self.closing = False
        self.events = queue.Queue()

        root.title("Kotonoha")
        root.geometry("760x520")

        bar = tk.Frame(root)
        bar.pack(fill=tk.X, padx=8, pady=8)
        self.start_btn = tk.Button(bar, text="開始", width=10, font=FONT, state=tk.DISABLED,
                                   command=self.start)
        self.start_btn.pack(side=tk.LEFT)
        self.stop_btn = tk.Button(bar, text="終了", width=10, font=FONT, state=tk.DISABLED,
                                  command=self.stop)
        self.stop_btn.pack(side=tk.LEFT, padx=(6, 0))
        tk.Button(bar, text="保存先を開く", font=FONT, command=self.open_folder).pack(side=tk.RIGHT)

        self.status = tk.StringVar(value="準備中（モデルを読み込んでいます）")
        tk.Label(root, textvariable=self.status, font=FONT, anchor="w").pack(fill=tk.X, padx=8)

        self.text = scrolledtext.ScrolledText(root, font=FONT, wrap=tk.WORD, state=tk.DISABLED)
        self.text.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.report_callback_exception = self.on_exception

        threading.Thread(target=self._load_model, daemon=True).start()
        self.root.after(200, self._poll)

    # ---- 別スレッド側（画面は直接触らず、events に積む）

    def _load_model(self):
        try:
            self.events.put(("ready", Transcriber()))
        except Exception as e:
            self.events.put(("fatal", f"{type(e).__name__}: {e}"))

    def _stop_session(self):
        self.session.stop()
        self.events.put(("stopped", self.session.path))

    # ---- 画面側

    def _poll(self):
        while True:
            try:
                kind, value = self.events.get_nowait()
            except queue.Empty:
                break
            getattr(self, "_on_" + kind)(value)
        self.root.after(200, self._poll)

    def _on_ready(self, transcriber):
        self.transcriber = transcriber
        self.start_btn.config(state=tk.NORMAL)
        self.status.set(f"停止中（{transcriber.device} で文字起こしします）")

    def _on_fatal(self, msg):
        self.status.set("エラー: モデルを読み込めませんでした")
        messagebox.showerror("Kotonoha", msg)

    def _on_text(self, line):
        self.text.config(state=tk.NORMAL)
        self.text.insert(tk.END, line + "\n")
        self.text.see(tk.END)
        self.text.config(state=tk.DISABLED)

    def _on_error(self, msg):
        self.status.set("エラーで録音が止まりました")
        messagebox.showerror("Kotonoha", msg)
        self.stop()

    def _on_stopped(self, path):
        self.session = None
        if self.closing:
            self.root.destroy()
            return
        self.start_btn.config(state=tk.NORMAL)
        self.status.set(f"停止中（保存先: {path.name if path else '-'}）")

    def start(self):
        self.session = Session(
            self.transcriber,
            OUT_DIR,
            on_text=lambda line: self.events.put(("text", line)),
            on_error=lambda msg: self.events.put(("error", msg)),
        )
        try:
            self.session.start()
        except Exception as e:
            self.session = None
            messagebox.showerror("Kotonoha", f"録音を始められませんでした。\n{type(e).__name__}: {e}")
            return
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        devices = " + ".join(self.session.device_names)
        self.status.set(f"録音中（{self.transcriber.device}）: {devices} → {self.session.path.name}")

    def stop(self):
        if self.session is None or self.stop_btn["state"] == tk.DISABLED:
            return
        self.stop_btn.config(state=tk.DISABLED)
        self.status.set("終了処理中（残りを文字にしています）")
        threading.Thread(target=self._stop_session, daemon=True).start()

    def open_folder(self):
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        os.startfile(OUT_DIR)

    def on_close(self):
        if self.session is None:
            self.root.destroy()
            return
        self.closing = True
        self.stop()

    def on_exception(self, exc, val, tb):
        messagebox.showerror("Kotonoha", "".join(traceback.format_exception(exc, val, tb)))


def main():
    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # 高解像度画面で文字がぼやけないように
    except Exception:
        pass
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
