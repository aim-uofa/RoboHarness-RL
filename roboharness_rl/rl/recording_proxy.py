"""Local vLLM recording proxy for RL rollout and evaluation."""

from __future__ import annotations

import argparse, hashlib, json, os, re, threading, time

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

def _write_atomic(path: str, obj) -> None:
    tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)

_IMG_URL = re.compile(r"^data:image/[A-Za-z0-9.+-]+;base64,")

_TAG_RE = re.compile(r"^(?:/r/(?P<tag>[A-Za-z0-9_.:-]{1,120}))?(?P<rest>/v1(?:/.*)?)$")

_STRICT_TOOL_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")

INVALID_TOOL_NAME = "invalid_tool_name"

def sanitize_tool_calls(out) -> int:
    """replace tool-call names that break LiteHarness's naming rule (sampled junk: template markup, newlines, CJK, dots)
    by INVALID_TOOL_NAME in the response handed to LiteHarness; the record keeps the raw reply. LiteHarness then refuses the call as
    tool_unavailable  instead of its cache-prefix check killing the episode
    on the next request . Returns the number of names replaced."""
    n = 0
    for c in out.get("choices", []) if isinstance(out.get("choices"), list) else []:
        for tc in ((c.get("message") or {}).get("tool_calls") or []):
            fn = tc.get("function") if isinstance(tc, dict) else None
            if isinstance(fn, dict) and not _STRICT_TOOL_NAME.fullmatch(str(fn.get("name") or "")):
                print(f"[relay] junk tool name replaced: {str(fn.get('name'))[:120]!r}", flush=True)
                fn["name"] = INVALID_TOOL_NAME
                n += 1
    return n

def _without_images(messages):
    """Messages with every image data URL replaced by data:image;sha256:<hash of the base64>,<base64 length>: the
    exact bytes stay in the harness's own request record (LiteHarness: native/agent-artifacts), the proxy record only
    identifies them."""
    out = []
    for m in messages:
        c = m.get("content") if isinstance(m, dict) else None
        if not isinstance(c, list):
            out.append(m)
            continue
        parts = []
        for part in c:
            url = (part.get("image_url") or {}).get("url", "") if isinstance(part, dict) and part.get("type") == "image_url" else ""
            if url and _IMG_URL.match(url):
                raw = url.split(",", 1)[1]
                parts.append({"type": "image_url", "image_url": {
                    "url": f"data:image;sha256:{hashlib.sha256(raw.encode()).hexdigest()},{len(raw)}"}})
            else:
                parts.append(part)
        out.append({**m, "content": parts})
    return out

def proxy(port: int, upstream: str, record: str, model: str | None, thinking: bool | None, timeout: float,
          sampling: dict | None = None) -> None:
    """OpenAI-compatible endpoint for a harness in front of a vLLM server on the same machine (Polar / Agent Lightning
    style capture). Every chat completion is forwarded with return_token_ids + logprobs; the exact prompt and response
    token ids and the response logprobs go to <record>/<tag>/calls.jsonl, where tag is the /r/<tag>/v1/... prefix of
    the request path (one tag per harness process, e.g. LiteHarness's DEEPSEEK_BASE_URL=http://127.0.0.1:PORT/r/<tag>/v1);
    the harness gets the plain response (token fields stripped). Tool schemas are stored once per hash as
    <record>/tools_<sha256>.json. reasoning_effort (not a vLLM field) is dropped; --thinking on|off sets
    chat_template_kwargs.enable_thinking. --sampling "temperature=0.7,top_p=0.8,top_k=20" fills sampling fields the
    harness did not send (vLLM's defaults are temperature 1.0 without top_p/top_k); the values are recorded with the
    request so RL training can match them. GET (e.g. /v1/models) is forwarded as is."""
    import requests

    sess = requests.Session()


    bases = [b.rstrip("/")[:-3] if b.rstrip("/").endswith("/v1") else b.rstrip("/") for b in upstream.split(",") if b.strip()]
    base = bases[0]
    pinned: dict[str, str] = {}
    os.makedirs(record, exist_ok=True)
    state_lock = threading.Lock()
    counters: dict[str, int] = {}
    tools_seen: set[str] = set()

    def next_index(tag: str) -> int:
        if tag not in counters:
            path = os.path.join(record, tag, "calls.jsonl")
            counters[tag] = sum(1 for _ in open(path)) if os.path.exists(path) else 0
        counters[tag] += 1
        return counters[tag] - 1

    class H(BaseHTTPRequestHandler):
        def _send(self, code: int, obj) -> None:
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            m = _TAG_RE.match(self.path)
            if not m:
                return self._send(404, {"error": f"unknown path {self.path}"})
            try:
                r = sess.get(base + m.group("rest"), timeout=60)
                self._send(r.status_code, r.json())
            except Exception as e:
                self._send(502, {"error": f"proxy upstream failed: {e!r}"[:500]})

        def do_POST(self):
            m = _TAG_RE.match(self.path)
            if not m:
                return self._send(404, {"error": f"unknown path {self.path}"})
            tag, rest = m.group("tag") or "untagged", m.group("rest")
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except Exception as e:
                return self._send(400, {"error": f"bad json: {e}"})
            wire = {k: v for k, v in body.items() if k != "reasoning_effort"}
            sid = self.headers.get("x-session-id")
            if not m.group("tag") and sid and re.fullmatch(r"[A-Za-z0-9:._-]{1,200}", sid):
                tag = sid.replace(":", "_")
            elif not m.group("tag") and model and body.get("model") and body["model"] != model:
                tag = str(body["model"])[:120]
            if model:
                wire["model"] = model
            if thinking is not None:
                wire["chat_template_kwargs"] = {**(wire.get("chat_template_kwargs") or {}), "enable_thinking": thinking}
            chat = rest.endswith("/chat/completions")
            if chat:
                wire.update(return_token_ids=True, logprobs=True, stream=False)
                wire.setdefault("top_logprobs", 0)
                for key, value in (sampling or {}).items():
                    wire.setdefault(key, value)
            target = base
            if len(bases) > 1 and sid:
                with state_lock:
                    target = pinned.setdefault(sid, bases[len(pinned) % len(bases)])
            t0 = time.time()
            try:
                r = sess.post(target + rest, json=wire, timeout=timeout)
                try:
                    out = r.json()
                except Exception:
                    out = {"error": r.text[:2000]}
                status = r.status_code
            except Exception as e:
                out, status = {"error": f"proxy upstream failed: {e!r}"[:500]}, 502
            latency = time.time() - t0
            if chat and isinstance(out, dict):
                tools = wire.get("tools")
                tools_sha = hashlib.sha256(json.dumps(tools, sort_keys=True).encode()).hexdigest() if tools else None
                choices = []
                for c in out.get("choices", []) if isinstance(out.get("choices"), list) else []:
                    lp = (c.get("logprobs") or {}).get("content") or []
                    choices.append({"index": c.get("index"), "finish_reason": c.get("finish_reason"),
                                    "message": c.get("message"), "token_ids": c.get("token_ids"),
                                    "logprobs": [x.get("logprob") for x in lp] if lp else None})
                rec = {"tag": tag, "t": round(t0, 3), "latency": round(latency, 2), "status": status,
                       "request": {**{k: v for k, v in wire.items() if k not in ("messages", "tools")},
                                   "messages": _without_images(wire.get("messages", [])), "tools_sha256": tools_sha},
                       "prompt_token_ids": out.get("prompt_token_ids"), "usage": out.get("usage"),
                       "choices": choices, "error": out.get("error")}
                with state_lock:
                    rec["idx"] = next_index(tag)
                    d = os.path.join(record, tag)
                    os.makedirs(d, exist_ok=True)
                    if tools_sha and tools_sha not in tools_seen:
                        _write_atomic(os.path.join(record, f"tools_{tools_sha}.json"), tools)
                        tools_seen.add(tools_sha)
                    with open(os.path.join(d, "calls.jsonl"), "a") as f:
                        f.write(json.dumps(rec) + "\n")
                out.pop("prompt_token_ids", None)
                for c in out.get("choices", []) if isinstance(out.get("choices"), list) else []:
                    c.pop("token_ids", None)
                    c.pop("logprobs", None)
                replaced = sanitize_tool_calls(out)
                if replaced:
                    print(f"[relay] {tag}: {replaced} junk tool name(s) replaced by {INVALID_TOOL_NAME}", flush=True)
            self._send(status, out)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    print(f"[relay] proxy on 127.0.0.1:{port} -> {','.join(bases)}, record {record}, model {model}, thinking {thinking}", flush=True)
    srv.serve_forever()

def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("proxy"); p.add_argument("--port", type=int, default=8070)
    p.add_argument("--upstream", required=True, help="vLLM base, e.g. http://127.0.0.1:8063/v1; several comma-separated: one per session")
    p.add_argument("--record", required=True, help="directory of <tag>/calls.jsonl records")
    p.add_argument("--model", default=None, help="served model name sent upstream (default: as requested)")
    p.add_argument("--thinking", choices=["on", "off"], default=None); p.add_argument("--timeout", type=float, default=3600.0)
    p.add_argument("--sampling", default="", help='defaults for fields the harness omits, e.g. "temperature=0.7,top_p=0.8,top_k=20"')
    a = ap.parse_args()
    if a.cmd == "proxy":
        sampling = {}
        for item in filter(None, a.sampling.split(",")):
            key, value = item.split("=", 1)
            sampling[key.strip()] = int(value) if key.strip() == "top_k" else float(value)
        proxy(a.port, a.upstream, a.record, a.model, None if a.thinking is None else a.thinking == "on", a.timeout, sampling)


if __name__ == "__main__":
    main()
