"""Chat with a model: one at a time, through the network.

Three kinds of API cover the services people use:
  - "openai": the OpenAI chat API, which also llama-server (`dofit run`), Ollama, LM Studio,
    Mistral, DeepSeek, xAI, Groq and OpenRouter speak;
  - "anthropic": Claude;
  - "gemini": Google Gemini.

Pure standard library (urllib), streams the answer piece by piece. API keys come from the
settings file (~/.config/dofit/gui.json, readable only by you) or the usual environment
variables (ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY, ...).
"""
import json
import os
import urllib.error
import urllib.parse
import urllib.request

CONFIG_PATH = os.path.normpath(os.path.expanduser("~/.config/dofit/gui.json"))
TIMEOUT = 300           # seconds without a byte before giving up (slow local models think long)
MAX_TOKENS = 8192       # Claude requires a limit; the others use their own default

# name shown -> kind, base URL, key environment variables, suggested models, where to get a key.
# The model lists are only a start: "Refresh" asks the service for what it offers now.
PROVIDERS = {
    "Claude (Anthropic)": dict(
        kind="anthropic", base="https://api.anthropic.com/v1", env=("ANTHROPIC_API_KEY",),
        models=["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"],
        key_url="https://console.anthropic.com/settings/keys"),
    "ChatGPT (OpenAI)": dict(
        kind="openai", base="https://api.openai.com/v1", env=("OPENAI_API_KEY",),
        models=["gpt-5", "gpt-5-mini"],
        key_url="https://platform.openai.com/api-keys"),
    "Gemini (Google)": dict(
        kind="gemini", base="https://generativelanguage.googleapis.com/v1beta",
        env=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        models=["gemini-2.5-pro", "gemini-2.5-flash"],
        key_url="https://aistudio.google.com/apikey"),
    "Mistral": dict(
        kind="openai", base="https://api.mistral.ai/v1", env=("MISTRAL_API_KEY",),
        models=["mistral-large-latest", "mistral-small-latest"],
        key_url="https://console.mistral.ai/api-keys"),
    "DeepSeek": dict(
        kind="openai", base="https://api.deepseek.com/v1", env=("DEEPSEEK_API_KEY",),
        models=["deepseek-chat", "deepseek-reasoner"],
        key_url="https://platform.deepseek.com/api_keys"),
    "Grok (xAI)": dict(
        kind="openai", base="https://api.x.ai/v1", env=("XAI_API_KEY",),
        models=["grok-4"],
        key_url="https://console.x.ai"),
    "Groq": dict(
        kind="openai", base="https://api.groq.com/openai/v1", env=("GROQ_API_KEY",),
        models=["llama-3.3-70b-versatile"],
        key_url="https://console.groq.com/keys"),
    "OpenRouter (many models)": dict(
        kind="openai", base="https://openrouter.ai/api/v1", env=("OPENROUTER_API_KEY",),
        models=["openrouter/auto"],
        key_url="https://openrouter.ai/keys"),
    "Other (OpenAI-compatible)": dict(
        kind="openai", base="http://localhost:11434/v1", env=(),
        models=[], key_url=""),
}


class CloudError(Exception):
    pass


# ------------------------------------------------------------------ settings --

def load_config(path=None):
    path = path or CONFIG_PATH          # looked up now, so tests can point it elsewhere
    try:
        with open(path, encoding="utf-8") as f:
            cfg = json.load(f)
        return cfg if isinstance(cfg, dict) else {}
    except (OSError, ValueError):
        return {}


def save_config(cfg, path=None):
    """Write the settings readable only by this user (they can hold API keys)."""
    path = path or CONFIG_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)      # no effect on Windows, where the profile folder is private
    except OSError:
        pass


def env_key(provider):
    for var in PROVIDERS.get(provider, {}).get("env", ()):
        if os.environ.get(var):
            return os.environ[var]
    return ""


# ------------------------------------------------------------------ requests --

def _request(url, body=None, headers=None, method=None):
    data = json.dumps(body).encode() if body is not None else None
    h = {"Content-Type": "application/json", "User-Agent": "dofit"}
    h.update(headers or {})
    req = urllib.request.Request(url, data=data, headers=h, method=method)
    try:
        return urllib.request.urlopen(req, timeout=TIMEOUT)
    except urllib.error.HTTPError as e:
        raise CloudError(_http_message(e)) from None
    except urllib.error.URLError as e:
        raise CloudError(f"cannot reach {urllib.parse.urlparse(url).netloc}: {e.reason}") from None


def _http_message(e):
    try:
        raw = e.read().decode("utf-8", "replace")
    except OSError:
        raw = ""
    msg = raw.strip()[:500]
    try:
        err = json.loads(raw)
        if isinstance(err, list) and err:
            err = err[0]
        err = err.get("error", err)
        msg = err.get("message", msg) if isinstance(err, dict) else str(err)
    except (ValueError, AttributeError):
        pass
    hint = {401: " (check the API key)", 403: " (the key has no access to this)",
            404: " (check the model name)", 429: " (rate limit or no credit left)"}.get(e.code, "")
    return f"HTTP {e.code}{hint}: {msg}"


def sse_events(lines):
    """Server-sent events: the JSON of each `data:` line, until [DONE]."""
    for raw in lines:
        line = raw.decode("utf-8", "replace").strip() if isinstance(raw, bytes) else raw.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        if data:
            try:
                yield json.loads(data)
            except ValueError:
                continue


def headers_for(kind, key):
    if kind == "anthropic":
        return {"x-api-key": key, "anthropic-version": "2023-06-01"}
    if kind == "gemini":
        return {"x-goog-api-key": key}
    return {"Authorization": f"Bearer {key}"} if key else {}


def build_request(kind, base, model, messages, system=""):
    """(url, body) for a streamed chat request. messages: [{"role": "user"|"assistant",
    "content": str}]."""
    base = base.rstrip("/")
    if kind == "anthropic":
        body = {"model": model, "max_tokens": MAX_TOKENS, "messages": messages, "stream": True}
        if system:
            body["system"] = system
        return f"{base}/messages", body
    if kind == "gemini":
        body = {"contents": [{"role": "model" if m["role"] == "assistant" else "user",
                              "parts": [{"text": m["content"]}]} for m in messages]}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        return f"{base}/models/{model}:streamGenerateContent?alt=sse", body
    msgs = ([{"role": "system", "content": system}] if system else []) + messages
    return f"{base}/chat/completions", {"model": model, "messages": msgs, "stream": True}


def pieces(kind, event):
    """(kind, text) pieces of one streamed event: "text" for the answer, "think" for
    reasoning that some models show before answering."""
    if kind == "anthropic":
        t = event.get("type")
        if t == "error":
            raise CloudError(event.get("error", {}).get("message", "error from Claude"))
        if t == "content_block_delta":
            d = event.get("delta", {})
            if d.get("type") == "text_delta":
                return [("text", d.get("text", ""))]
            if d.get("type") == "thinking_delta":
                return [("think", d.get("thinking", ""))]
        return []
    if kind == "gemini":
        if "error" in event:
            raise CloudError(event["error"].get("message", "error from Gemini"))
        out = []
        for c in event.get("candidates", [])[:1]:
            for part in c.get("content", {}).get("parts", []):
                if part.get("text"):
                    out.append(("think" if part.get("thought") else "text", part["text"]))
        return out
    if "error" in event:
        err = event["error"]
        raise CloudError(err.get("message", str(err)) if isinstance(err, dict) else str(err))
    out = []
    for c in event.get("choices", [])[:1]:
        d = c.get("delta", {})
        for field in ("reasoning_content", "reasoning"):   # llama-server, DeepSeek / OpenRouter
            if isinstance(d.get(field), str) and d[field]:
                out.append(("think", d[field]))
                break
        if d.get("content"):
            out.append(("text", d["content"]))
    return out


def is_local(base):
    """True for a server on this computer (llama-server, LM Studio, Ollama)."""
    host = urllib.parse.urlparse(base).hostname or ""
    return host in ("localhost", "127.0.0.1", "::1")


def is_context_error(err):
    """The server refused because the conversation does not fit in the model's context."""
    m = str(err or "").lower()
    return "context" in m and any(w in m for w in ("exceed", "too long", "too large", "size"))


def stream_chat(kind, base, key, model, messages, system="", stop=None, extra=None, info=None):
    """Yield (kind, text) pieces of the answer as they arrive. `stop()` returning True
    ends the answer early. `extra`: more request fields, for OpenAI-compatible local servers
    only (cloud services refuse fields they do not know). `info` (a dict) gets "finish", the
    OpenAI finish_reason: "length" from a local server means the context was full."""
    if not model:
        raise CloudError("choose a model first")
    url, body = build_request(kind, base, model, messages, system)
    if extra and kind == "openai" and is_local(base):
        body.update(extra)
    resp = _request(url, body, headers_for(kind, key))
    try:
        for event in sse_events(resp):
            if stop and stop():
                return
            if info is not None and kind == "openai":
                for c in event.get("choices", [])[:1]:
                    if c.get("finish_reason"):
                        info["finish"] = c["finish_reason"]
            yield from pieces(kind, event)
    finally:
        resp.close()


def list_models(kind, base, key):
    """Model names the service offers to this key, sorted."""
    base = base.rstrip("/")
    h = headers_for(kind, key)
    if kind == "gemini":
        with _request(f"{base}/models?pageSize=1000", headers=h) as r:
            data = json.load(r)
        return sorted(m["name"].split("/", 1)[-1] for m in data.get("models", [])
                      if "generateContent" in m.get("supportedGenerationMethods", []))
    url = f"{base}/models" + ("?limit=1000" if kind == "anthropic" else "")
    with _request(url, headers=h) as r:
        data = json.load(r)
    return sorted(m["id"] for m in data.get("data", []) if m.get("id"))
