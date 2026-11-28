# -*- coding: utf-8 -*-
"""Kotonoha: claude -p（Claude Code の非対話実行）の応答時間テスト。

文字起こしテキストと質問を claude -p に渡し、
  - 最初の文字が返るまでの時間
  - 回答が完了するまでの時間
を測る。結果は claude_result.json / claude_result.txt に保存する。
標準ライブラリだけで動く。
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULT_JSON = HERE / "claude_result.json"
RESULT_TXT = HERE / "claude_result.txt"
TIMEOUT_SEC = 120

# コマンドライン引数は ASCII のみにする（Windows のシェル経由での文字化けを避けるため）。
# 日本語の指示と本文は標準入力（UTF-8）で渡す。
SYSTEM_PROMPT = (
    "You answer questions about a live meeting transcript. "
    "Answer in Japanese in one to three sentences, based only on the transcript. "
    "If the transcript does not contain the answer, say so."
)

FALLBACK_TRANSCRIPT = (
    "それでは定例を始めます。まず進捗ですが、認証機能の実装は予定どおり今週金曜に完了見込みです。"
    "一方で検索機能は、外部APIの仕様変更の影響で3日ほど遅れています。"
    "対策として、来週月曜に田中さんと仕様の再確認を行い、火曜から実装を再開します。"
    "リリース日は当初の予定から変更せず、テスト期間を2日短縮して吸収する方針です。"
)

QUESTIONS = [
    "この話の要点を一文でまとめてください。",
    "話の中で、原因として挙げられているものは何ですか？",
]

MODELS = ["haiku", "sonnet"]


def log(msg=""):
    print(msg, flush=True)


def load_transcript():
    p = HERE / "result.json"
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        for r in data.get("runs", []):
            if r.get("ok") and r.get("text"):
                return r["text"], "result.json（文字起こしテストの結果）"
    except Exception:
        pass
    return FALLBACK_TRANSCRIPT, "組み込みのサンプル文"


def child_env():
    env = dict(os.environ)
    removed = []
    # APIキーがあると -p 実行では契約プランではなくAPI課金になるため、テストでは外す。
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        if k in env:
            removed.append(k)
            del env[k]
    return env, removed


def run_capture(cmd, env, timeout=30):
    try:
        out = subprocess.run(cmd, env=env, capture_output=True, timeout=timeout)
        text = (out.stdout or b"").decode("utf-8", "replace").strip()
        err = (out.stderr or b"").decode("utf-8", "replace").strip()
        return out.returncode, text, err
    except Exception as e:
        return None, "", f"{type(e).__name__}: {e}"


def ask(claude, env, model, transcript, question):
    prompt = f"【会議の文字起こし】\n{transcript}\n\n【質問】\n{question}\n"
    cmd = [
        claude, "-p",
        "--model", model,
        "--system-prompt", SYSTEM_PROMPT,
        "--disallowedTools", "*",
        "--strict-mcp-config",
        "--disable-slash-commands",
        "--no-session-persistence",
        "--output-format", "stream-json",
        "--verbose",
        "--include-partial-messages",
    ]
    res = {"model": model, "question": question, "ok": False}
    errf = tempfile.TemporaryFile()
    t0 = time.perf_counter()
    try:
        proc = subprocess.Popen(
            cmd, env=env, cwd=str(HERE),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errf,
        )
        proc.stdin.write(prompt.encode("utf-8"))
        proc.stdin.close()

        first_event = None
        first_text = None
        streamed = []
        final = None
        init = None
        for raw in proc.stdout:
            now = time.perf_counter() - t0
            if now > TIMEOUT_SEC:
                proc.kill()
                res["error"] = f"{TIMEOUT_SEC}秒でタイムアウト"
                break
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                res.setdefault("non_json_lines", []).append(line[:300])
                continue
            if first_event is None:
                first_event = now
            typ = ev.get("type")
            if typ == "system" and ev.get("subtype") == "init":
                init = ev
            elif typ == "stream_event":
                delta = (ev.get("event") or {}).get("delta") or {}
                if delta.get("type") == "text_delta":
                    if first_text is None:
                        first_text = now
                    streamed.append(delta.get("text", ""))
            elif typ == "result":
                final = ev
        proc.wait(timeout=30)
        total = time.perf_counter() - t0

        res["exit_code"] = proc.returncode
        res["total_sec"] = round(total, 2)
        res["first_event_sec"] = round(first_event, 2) if first_event is not None else None
        res["first_text_sec"] = round(first_text, 2) if first_text is not None else None
        if init:
            res["init"] = {
                "model": init.get("model"),
                "tools": len(init.get("tools") or []),
                "mcp_servers": len(init.get("mcp_servers") or []),
                "claude_code_version": init.get("claude_code_version"),
                "apiKeySource": init.get("apiKeySource"),
            }
        if final:
            res["answer"] = final.get("result")
            res["is_error"] = final.get("is_error")
            res["duration_ms"] = final.get("duration_ms")
            res["duration_api_ms"] = final.get("duration_api_ms")
            res["total_cost_usd_estimate"] = final.get("total_cost_usd")
            res["usage"] = final.get("usage")
            res["ok"] = proc.returncode == 0 and not final.get("is_error") and bool(final.get("result"))
        else:
            res["answer"] = "".join(streamed) or None
        errf.seek(0)
        stderr = errf.read().decode("utf-8", "replace").strip()
        if stderr:
            res["stderr"] = stderr[-1500:]
        if not res["ok"] and "error" not in res:
            res["error"] = "回答を取得できませんでした（詳細は answer / stderr を参照）"
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"
        res["traceback"] = traceback.format_exc()
    finally:
        errf.close()
    return res


def write_results(result):
    RESULT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["Kotonoha claude -p 応答時間テスト結果", ""]
    lines.append(f"claude: {result.get('claude_path')}")
    lines.append(f"version: {result.get('claude_version')}")
    lines.append(f"テストで外した環境変数: {result.get('removed_env') or 'なし'}")
    lines.append(f"文字起こし: {result.get('transcript_source')}（{result.get('transcript_chars')}文字）")
    if result.get("error"):
        lines.append(f"エラー: {result['error']}")
    lines.append("")
    for r in result.get("runs", []):
        lines.append(f"=== {r['model']} / {r['question']} ===")
        if r.get("ok"):
            lines.append(f"最初の文字まで: {r.get('first_text_sec')}秒 / 完了まで: {r.get('total_sec')}秒")
            lines.append(f"（うちAPI処理: {r.get('duration_api_ms')}ms）")
        else:
            lines.append(f"失敗: {r.get('error')}")
            if r.get("stderr"):
                lines.append(f"stderr: {r['stderr']}")
        lines.append(f"回答: {r.get('answer')}")
        lines.append("")
    RESULT_TXT.write_text("\n".join(lines), encoding="utf-8")


def main():
    result = {"runs": []}
    try:
        claude = shutil.which("claude")
        result["claude_path"] = claude
        if not claude:
            raise RuntimeError("claude コマンドが見つかりません（PATHに無い）。")
        env, removed = child_env()
        result["removed_env"] = removed
        if removed:
            log(f"注意: {', '.join(removed)} が設定されています。このテストでは外して実行します。")

        code, out, err = run_capture([claude, "--version"], env)
        result["claude_version"] = out or err
        log(f"claude: {claude}")
        log(f"version: {result['claude_version']}")

        transcript, source = load_transcript()
        result["transcript_source"] = source
        result["transcript_chars"] = len(transcript)
        log(f"文字起こし: {source}（{len(transcript)}文字）")

        for model in MODELS:
            for q in QUESTIONS:
                log("")
                log(f"[{model}] 質問: {q}")
                r = ask(claude, env, model, transcript, q)
                result["runs"].append(r)
                if r.get("ok"):
                    log(f"[{model}] 最初の文字まで {r.get('first_text_sec')}秒 / 完了まで {r.get('total_sec')}秒")
                    log(f"[{model}] 回答: {r.get('answer')}")
                else:
                    log(f"[{model}] 失敗: {r.get('error')}")
                    if r.get("stderr"):
                        log(f"[{model}] stderr: {r['stderr'][:500]}")
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        result["traceback"] = traceback.format_exc()
        log(f"エラー: {result['error']}")
    finally:
        write_results(result)
        log("")
        log(f"結果を保存しました: {RESULT_TXT}")
    return 1 if result.get("error") else 0


if __name__ == "__main__":
    sys.exit(main())
