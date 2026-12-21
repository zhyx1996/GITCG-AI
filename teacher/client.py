"""Stateless chat-completions adapter. No retries, redirects, conversations or raw response logs."""
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from time import monotonic
from urllib.parse import urlsplit

import requests

from bridge import require
from .view import compact


def parse_choice(text, count, reason_log=None, plans=None):
    fields = {"action"} if reason_log is None else {"action", "reason"}
    optional = set() if plans is None else {"strategy", "round_plan", "action_sequence_plan"}
    def unique(pairs):
        require(len(dict(pairs)) == len(pairs), "duplicate field")
        return dict(pairs)
    require(type(text) is str and len(text) <= (2048 if optional else 512), "invalid response length")
    obj = json.loads(text, object_pairs_hook=unique)
    require(type(obj) is dict and fields <= set(obj) <= fields | optional, "unexpected fields")
    index = obj["action"]
    require(type(index) is int and 0 <= index < count, "invalid local action")
    if reason_log is not None:
        reason = obj["reason"]
        require(type(reason) is str and 0 < len(reason.strip()) <= 60 and len(reason.splitlines()) == 1
                and not any(c in reason for c in "<>") and any("一" <= c <= "龥" for c in reason), "bad purpose")
        updates = {}
        if plans is not None:
            for key in ("strategy", "round_plan", "action_sequence_plan"):
                if key == "action_sequence_plan" and key not in obj and key not in plans:
                    continue
                value = obj.get(key, plans.get(key))
                require(isinstance(value, str) and 0 < len(value.strip()) <= 100
                        and value.isprintable() and not any(c in value for c in "<>"), "bad plan")
                if key in obj:
                    updates[key] = value.strip()
        reason_log.update(reason=reason.strip(),reason_source="decision", **updates)
    return index


def request_body(model, messages, output, no_thinking=False, reasoning_effort=None,
                 native_thinking=False, native_thinking_type="disabled"):
    body = {"model": model, "messages": messages, "max_tokens": output, "stream": False}
    if reasoning_effort is not None:
        require(not no_thinking and reasoning_effort in ("low", "high"), "invalid reasoning effort")
        body["reasoning_effort"] = reasoning_effort
    if no_thinking:
        body.update(thinking={"type": "disabled"}, reasoning_effort="none")
    if native_thinking:
        require(not no_thinking and reasoning_effort is None, "conflicting thinking modes")
        require(native_thinking_type in ("enabled", "disabled"), "invalid native thinking type")
        body["thinking"] = {"type": native_thinking_type}
    return body


class Chat:
    def __init__(self, endpoint, route, timeout):
        address = urlsplit(endpoint)
        loopback = address.hostname in {"127.0.0.1", "localhost", "::1"}
        require(address.hostname and not (address.username or address.password or address.query or address.fragment)
                and (address.scheme == "https" or (loopback and address.scheme == "http")),
                "use a full HTTPS endpoint without credentials or a query, or a loopback HTTP endpoint")
        self.endpoint, self.timeout = endpoint, timeout
        self.session = requests.Session()
        self.session.trust_env = False
        if not loopback and route == "proxy":
            self.session.proxies = requests.utils.get_environ_proxies(endpoint)
        if not loopback:
            key = os.environ.get("GITCG_TEACHER_KEY")
            require(bool(key), "GITCG_TEACHER_KEY must be set for a remote endpoint")
            self.session.headers["Authorization"] = "Bearer " + key

    def __call__(self, body):
        with self.session.post(self.endpoint, json=body, timeout=(8, self.timeout),
                               allow_redirects=False) as response:
            if response.status_code != 200:
                raise RuntimeError("HTTP_"+str(response.status_code))
            return response.json()

    def close(self):
        self.session.close()


@dataclass
class Budget:
    max_calls: int
    token_budget: int
    output: int = 128
    calls: int = 0
    charged: int = 0
    reported: int = 0
    failures: int = 0
    halted: str = ""

    def ask(self, send, body, count, log, with_reason=False, plans=None):
        # Input accounting varies between providers. Reserve UTF-8 bytes plus room for
        # chat formatting, reconcile with returned usage, and halt on ambiguous charges.
        size = len(compact(body["messages"]).encode())
        reserve = size + int(body.get("max_tokens", self.output)) + 256
        log.update(prompt_utf8=size, prompt_sha256=sha256(compact(body).encode()).hexdigest())
        if self.halted or self.calls >= self.max_calls or self.charged + reserve > self.token_budget:
            log["skip"] = self.halted or ("call_limit" if self.calls >= self.max_calls else "token_limit")
            return None
        self.calls += 1
        self.charged += reserve
        log.update(request=self.calls, reserved=reserve)
        start = monotonic()
        try:
            try:
                data = send(body)
            except requests.Timeout:
                self.halted = "timeout"
            except requests.RequestException:
                self.halted = "transport_error"
            except RuntimeError as exc:
                self.halted = str(exc) if str(exc).startswith("HTTP_") and str(exc)[5:].isdigit() else "api_error"
            except (TypeError, ValueError):
                self.halted = "bad_envelope"
            if self.halted:
                log["error"] = self.halted
                self.failures += 1
                return None
            usage = data.get("usage") if type(data) is dict else None
            total = usage.get("total_tokens") if type(usage) is dict else None
            if type(total) is int and total > 0:
                self.reported += total
                self.charged += total - reserve
                log["usage"] = {k: usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")
                                if type(usage.get(k)) is int}
                details = usage.get("completion_tokens_details")
                if isinstance(details, dict) and type(details.get("reasoning_tokens")) is int:
                    log["usage"]["reasoning_tokens"] = details["reasoning_tokens"]
                if self.charged >= self.token_budget:
                    self.halted = "token_limit"
            else:
                self.halted = "usage_missing"
                log["warning"] = self.halted
            try:
                reply = data["choices"][0]
                require(reply.get("finish_reason") in ("stop", None), "incomplete response")
                return parse_choice(reply["message"]["content"], count, log if with_reason else None, plans)
            except (AttributeError, TypeError, KeyError, IndexError, ValueError):
                self.failures += 1
                log["error"] = "invalid_response"
                if self.failures >= 2:
                    self.halted = "error_limit"
                return None
        finally:
            log["latency_ms"] = round((monotonic() - start)*1000)
