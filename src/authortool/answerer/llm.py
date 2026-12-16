from __future__ import annotations

import contextvars
import os
import time

PROVIDERS = {
    "minimax": {"key": "MINIMAX_API_KEY", "model": "MiniMax-M4", "base_url": "https://api.minimax.io/anthropic"},
    "claude": {"key": "ANTHROPIC_API_KEY", "model": "claude-opus-5-5", "base_url": None},
    "openai": {"key": "OPENAI_API_KEY", "model": "", "base_url": None},
}

PROVIDER = os.getenv("WRITER_PROVIDER", "minimax")
CHOSEN: contextvars.ContextVar = contextvars.ContextVar("provider", default=None)
_clients: dict[str, object] = {}


def settings(provider: str | None = None) -> dict:
    name = provider or CHOSEN.get() or PROVIDER
    if name not in PROVIDERS:
        raise RuntimeError(f"Unknown writer provider {name}. Use one of: {', '.join(PROVIDERS)}")
    p = dict(PROVIDERS[name], name=name)
    p["model"] = os.getenv(f"WRITER_{name.upper()}_MODEL", p["model"])
    if not os.getenv(p["key"]):
        raise RuntimeError(f"Set {p['key']} in the environment to write with {name}")
    if not p["model"]:
        raise RuntimeError(f"Set WRITER_{name.upper()}_MODEL to the model name to use with {name}")
    return p


def available() -> list[dict]:
    return [{"name": n, "model": os.getenv(f"WRITER_{n.upper()}_MODEL", p["model"]),
             "ready": bool(os.getenv(p["key"])) and bool(os.getenv(f"WRITER_{n.upper()}_MODEL", p["model"]))}
            for n, p in PROVIDERS.items()]


def _client(p: dict):
    if p["name"] not in _clients:
        if p["name"] == "openai":
            try:
                import openai
            except ImportError:
                raise RuntimeError("pip install openai to write with OpenAI") from None
            _clients[p["name"]] = openai.OpenAI(api_key=os.getenv(p["key"]), max_retries=2, timeout=600)
        else:
            import anthropic
            _clients[p["name"]] = anthropic.Anthropic(api_key=os.getenv(p["key"]), base_url=p["base_url"],
                                                      max_retries=2, timeout=600)
    return _clients[p["name"]]


def ask(system: str, user: str, most: int = 32000, effort: str = "low", provider: str | None = None,
        log: list | None = None, tries: int = 3) -> str:
    for attempt in range(tries):
        try:
            return _ask(system, user, most, effort, provider, log)
        except Exception as err:
            if attempt == tries - 1 or not _passing(err):
                raise
            time.sleep(5 * (attempt + 1))


def _passing(err: Exception) -> bool:
    name = type(err).__name__
    status = getattr(err, "status_code", None)
    return (name in ("ReadError", "RemoteProtocolError", "ConnectError", "ReadTimeout", "APIConnectionError",
                     "APITimeoutError", "InternalServerError", "OverloadedError")
            or status in (408, 409, 500, 502, 503, 504, 529) or "incomplete answer" in str(err))


def _ask(system: str, user: str, most: int, effort: str, provider: str | None, log: list | None) -> str:
    p = settings(provider)
    client, start = _client(p), time.time()
    if p["name"] == "openai":
        reply = client.responses.create(model=p["model"], instructions=system, input=user,
                                        max_output_tokens=most, reasoning={"effort": effort})
        text, done = (reply.output_text or "").strip(), reply.status == "completed"
        used = (reply.usage.input_tokens, reply.usage.output_tokens) if reply.usage else (0, 0)
    else:
        extra = {"output_config": {"effort": effort}}
        if p["name"] == "claude":
            extra["thinking"] = {"type": "adaptive"}
        with client.messages.stream(model=p["model"], max_tokens=most, system=system, extra_body=extra,
                                    messages=[{"role": "user", "content": user}]) as stream:
            reply = stream.get_final_message()
        text = "".join(getattr(b, "text", "") for b in reply.content).strip()
        done, used = reply.stop_reason != "max_tokens", (reply.usage.input_tokens, reply.usage.output_tokens)
    if log is not None:
        log.append({"provider": p["name"], "model": p["model"], "seconds": round(time.time() - start),
                    "in": used[0], "out": used[1]})
    if not text or not done:
        raise RuntimeError("The AI service returned an incomplete answer. Try again.")
    return text
