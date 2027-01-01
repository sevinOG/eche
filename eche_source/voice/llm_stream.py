"""Streaming text generation for live voice turns.

Uses the same backend, model, prompt building and token budget as
``core.client.call_groq_turn`` (nothing about model selection changes), but asks
the provider for a streamed reply and yields text deltas as they arrive.

If streaming is not possible (missing key, provider error before the first
token, managed runtime not ready, media attached), ``VoiceStream.fallback`` is
set and the caller uses the normal non-streaming ``call_groq_turn``.
"""

from __future__ import annotations

import asyncio
import json
from typing import AsyncIterator

STREAM_TIMEOUT_S = 90.0
FAST_STREAM_TIMEOUT_S = 30.0


class VoiceStream:
    """Async iterator of reply text deltas."""

    def __init__(self) -> None:
        self.fallback = False
        self.reason = ""
        self.backend = ""
        self.emitted = False
        self.model_mode = "main"
        self.model_name = ""
        self.fast_fallback_reason = ""
        # Tool calls seen in the stream (only when tools were offered).
        self.tool_calls: list[dict] = []
        self._tool_acc: dict[int, dict] = {}
        self.tools_offered = False

    def add_tool_deltas(self, obj) -> None:
        """Collect streamed tool_calls fragments (OpenAI delta or Ollama message)."""
        if not self.tools_offered or not isinstance(obj, dict):
            return
        try:
            choices = obj.get("choices") or []
            calls = None
            if choices and isinstance(choices[0], dict):
                calls = (choices[0].get("delta") or {}).get("tool_calls")
                if calls is None:
                    calls = (choices[0].get("message") or {}).get("tool_calls")
            if calls is None:
                calls = (obj.get("message") or {}).get("tool_calls")
            for pos, tc in enumerate(calls or []):
                if not isinstance(tc, dict):
                    continue
                idx = tc.get("index", pos)
                slot = self._tool_acc.setdefault(int(idx), {"name": "", "arguments": ""})
                fn = tc.get("function") or {}
                if isinstance(fn, dict):
                    if fn.get("name"):
                        if not slot["name"]:
                            slot["name"] = str(fn["name"])
                    args = fn.get("arguments")
                    if isinstance(args, dict):
                        slot["arguments_obj"] = args
                    elif isinstance(args, str):
                        slot["arguments"] += args
        except Exception:
            return

    def finish_tool_calls(self) -> None:
        out = []
        for idx in sorted(self._tool_acc):
            slot = self._tool_acc[idx]
            if not slot.get("name"):
                continue
            args = slot.get("arguments_obj")
            if args is None:
                try:
                    args = json.loads(slot.get("arguments") or "{}")
                except Exception:
                    args = {}
            out.append({"name": slot["name"], "arguments": args if isinstance(args, dict) else {}})
        self.tool_calls = out

    def _fail(self, reason: str) -> None:
        if not self.emitted:
            self.fallback = True
        self.reason = reason


def _prepare(prompt, user_id, max_completion_tokens, extra_system, tools=None, images=None, include_tool_note=True):
    """Mirror call_groq_turn's budget and message building. Returns (messages, budget, backend, model)."""
    from core import client as c

    local_chat = c._is_local_chat(user_id)
    if max_completion_tokens is None:
        max_completion_tokens = (
            c.local_completion_tokens() if local_chat else c.channel_completion_tokens()
        )
    else:
        max_completion_tokens = c.clamp_completion_tokens(
            max_completion_tokens, c.CHAT_COMPLETION_TOKENS
        )
    from core.ctx_budget import clamp_reply_tokens

    max_completion_tokens = clamp_reply_tokens(max_completion_tokens)
    visible_tokens = max_completion_tokens
    backend = c._provider_backend()
    model = c._model()
    max_completion_tokens = c._first_call_tokens(
        max_completion_tokens, local_chat=local_chat, backend=backend, model=model
    )
    messages = c.chat_messages(
        prompt,
        memory_block="",
        tools=tools or None,
        extra_system=extra_system,
        include_tool_note=include_tool_note,
        concise=True,
        job=None,
        images=images or None,
        reply_tokens=max_completion_tokens,
    )
    return messages, max_completion_tokens, visible_tokens, backend, model


def _delta_from_openai_obj(obj) -> str:
    try:
        choices = obj.get("choices") or []
        if not choices:
            return ""
        delta = choices[0].get("delta") or {}
        content = delta.get("content")
        if content is None:
            # Ollama native stream
            content = (obj.get("message") or {}).get("content")
        if isinstance(content, list):
            content = "".join(
                str(p.get("text") or "") for p in content if isinstance(p, dict)
            )
        return content if isinstance(content, str) else ""
    except Exception:
        return ""


def _native_delta(obj) -> str:
    msg = obj.get("message") if isinstance(obj, dict) else None
    if isinstance(msg, dict):
        content = msg.get("content")
        return content if isinstance(content, str) else ""
    return ""


async def _iter_http_lines(resp) -> AsyncIterator[bytes]:
    buf = b""
    async for chunk in resp.content.iter_any():
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            yield line
    if buf:
        yield buf


async def _stream_http(url: str, body: dict, headers: dict, native: bool, stream: VoiceStream):
    import aiohttp

    timeout = aiohttp.ClientTimeout(total=STREAM_TIMEOUT_S, sock_read=STREAM_TIMEOUT_S)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.post(url, json=body, headers=headers) as resp:
            if resp.status != 200:
                stream._fail(f"http_{resp.status}")
                return
            async for raw in _iter_http_lines(resp):
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                if native:
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    if isinstance(obj, dict) and obj.get("error"):
                        stream._fail("provider_error")
                        return
                    text = _native_delta(obj)
                    stream.add_tool_deltas(obj)
                else:
                    if line.startswith("data:"):
                        line = line[5:].strip()
                    elif not line.startswith("{"):
                        continue
                    if line == "[DONE]":
                        break
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    if isinstance(obj, dict) and obj.get("error") and not obj.get("choices"):
                        stream._fail("provider_error")
                        return
                    text = _delta_from_openai_obj(obj)
                    stream.add_tool_deltas(obj)
                if text:
                    stream.emitted = True
                    yield text


async def _stream_groq(messages, model, budget, stream: VoiceStream):
    from core import client as c

    try:
        from groq import AsyncGroq
    except ImportError:
        stream._fail("groq_missing")
        return
    key = c._api_key()
    if not key:
        stream._fail("no_key")
        return
    messages = await c._outgoing_messages_async(messages)
    kwargs = {
        "model": c._safe_chat_model(model),
        "messages": messages,
        "temperature": 0.6,
        "max_completion_tokens": budget,
        "top_p": 0.95,
        "stream": True,
        "stop": None,
    }
    effort = "none"
    parsed = None
    try:
        if c.reasoning_enabled():
            effort = None
            parsed = "parsed"
            kwargs["max_completion_tokens"] = budget + c._think_room()
    except Exception:
        pass
    if effort is not None:
        kwargs["reasoning_effort"] = effort
    if parsed:
        kwargs["reasoning_format"] = parsed
    if stream.tools_offered and getattr(stream, "_tools", None):
        kwargs["tools"] = stream._tools
    client = AsyncGroq(api_key=key)
    try:
        completion = await client.chat.completions.create(**kwargs)
    except Exception as exc:
        if "reasoning_effort" in kwargs and "reasoning" in str(exc).lower():
            kwargs.pop("reasoning_effort", None)
            try:
                completion = await client.chat.completions.create(**kwargs)
            except Exception as exc2:
                stream._fail(f"groq_{type(exc2).__name__}")
                return
        else:
            stream._fail(f"groq_{type(exc).__name__}")
            return
    async for chunk in completion:
        try:
            delta = chunk.choices[0].delta.content if chunk.choices else None
        except Exception:
            delta = None
        if stream.tools_offered:
            try:
                stream.add_tool_deltas(chunk.model_dump())
            except Exception:
                pass
        if delta:
            stream.emitted = True
            yield delta


def _llamacpp_stream_sync(payload: dict, timeout: float, loop, queue: asyncio.Queue, target, stream=None) -> None:
    """Worker thread: POST stream=true to a llama-server and push deltas to queue."""
    from core.providers import llamacpp as lc

    if stream is None:
        stream = VoiceStream()

    def put(item):
        loop.call_soon_threadsafe(queue.put_nowait, item)

    try:
        url, headers, session, model, secrets = target
        wire = lc._wire_body(payload, model=model, levels=lc._template_levels(session, url, headers))
        wire["stream"] = True
        resp = session.post(url, json=wire, headers=headers, timeout=timeout, allow_redirects=False, stream=True)
        if int(getattr(resp, "status_code", 0) or 0) != 200:
            put(("fail", f"http_{getattr(resp, 'status_code', '?')}"))
            return
        for raw in resp.iter_lines():
            if not raw:
                continue
            line = raw.decode("utf-8", "replace").strip() if isinstance(raw, bytes) else str(raw).strip()
            if line.startswith("data:"):
                line = line[5:].strip()
            if line == "[DONE]":
                break
            try:
                obj = json.loads(line)
            except Exception:
                continue
            text = _delta_from_openai_obj(obj)
            if stream.tools_offered:
                put(("tool", obj))
            if text:
                put(("delta", text))
    except Exception as exc:
        put(("fail", f"llamacpp_{type(exc).__name__}"))
    finally:
        put(("done", None))


async def _llamacpp_target(payload):
    """Return (url, headers, session, model, secrets) for the configured llama.cpp server, or an error string.

    Mirrors core.providers.llamacpp.post: an external loopback host from
    ECHE_RUNTIME_URL, otherwise the managed runtime through the local queue.
    """
    from core.providers import llamacpp as lc

    raw = lc._host_raw()
    if raw:
        if not lc._loopback(raw):
            return "not_loopback"
        chat = lc._completions_url(raw)
        await asyncio.to_thread(lc._refresh_props, raw)
        return (chat, lc._auth_headers(), lc._open_session(), "", ())
    return None


async def _stream_llamacpp(payload: dict, stream: VoiceStream):
    from core.providers import llamacpp as lc

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    target = await _llamacpp_target(payload)
    if isinstance(target, str):
        stream._fail(target)
        return
    if target is not None:
        worker = asyncio.ensure_future(
            asyncio.to_thread(_llamacpp_stream_sync, payload, STREAM_TIMEOUT_S, loop, queue, target, stream)
        )
        async for item in _drain(queue, stream=stream):
            yield item
        await worker
        return

    # Managed runtime: same startup/queue path as a normal call, streaming inside the job.
    ready, _reason = lc._runtime_parts()
    if not ready or not lc._queue_enabled():
        stream._fail("managed_unavailable")
        return
    alias = lc._alias()
    if not alias:
        stream._fail("no_model")
        return
    chat_client = lc._mod("core.runtime.chat_client")
    config = lc._mod("core.runtime.config")
    gguf = lc._mod("core.runtime.gguf")
    manager_mod = lc._mod("core.runtime.manager")
    swap = lc._mod("core.runtime.swap")
    local_queue = lc._mod("core.local_queue")
    try:
        rows = list(gguf.discover() or [])
    except Exception:
        rows = []
    match = next((row for row in rows if str(getattr(row, "alias", "") or "") == alias), None)
    if match is None:
        stream._fail("model_missing")
        return
    try:
        exe = config.find_server_exe()
        footprint = swap.chat_footprint(
            getattr(match, "path", ""), getattr(match, "mmproj", "") or "", ctx=lc.effective_ctx(), exe=exe
        )
        footprint_i = int(footprint)
    except Exception:
        stream._fail("managed_setup")
        return
    offload_plan = None
    effective_bytes = footprint_i
    try:
        residency_mod = lc._mod("core.runtime.residency")
        offload_mod = lc._mod("core.runtime.offload")
        budget = residency_mod.GpuBudget.from_env()
        room = max(0, int(budget.total_bytes) - int(budget.reserve_bytes))
        if footprint_i > room:
            plan = offload_mod.plan_chat_offload(
                getattr(match, "path", ""), getattr(match, "mmproj", "") or "", ctx=lc.effective_ctx(), exe=exe, budget=budget
            )
            if plan is not None and plan.partial:
                offload_plan = plan
                effective_bytes = int(plan.gpu_bytes)
            elif plan is not None and plan.method == "impossible":
                offload_plan = plan
    except Exception:
        offload_plan = None
    handle = chat_client.ChatHandle(
        manager_mod.get_manager(), alias, str(exe), str(getattr(match, "path", "") or ""),
        mmproj=str(getattr(match, "mmproj", "") or ""), nbytes=effective_bytes, offload=offload_plan,
    )

    async def _job():
        from core.runtime.chat_client import assert_loopback
        from core.runtime.server import loopback_session

        server = manager_mod.get_manager().live(alias)
        if server is None:
            queue.put_nowait(("fail", "no_server"))
            queue.put_nowait(("done", None))
            return {"error": "no server"}
        port = int(getattr(server, "port"))
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        assert_loopback(url)
        headers = {
            "Authorization": "Bearer " + str(getattr(server, "api_key", "") or ""),
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        await asyncio.to_thread(
            _llamacpp_stream_sync, payload, STREAM_TIMEOUT_S, loop, queue,
            (url, headers, loopback_session(), alias, ()), stream,
        )
        return {}

    async def _voice_stream_job():
        try:
            res = await local_queue.run_local(
                "", alias, _job, label="chat", run_timeout=STREAM_TIMEOUT_S * 3 + 30,
                engine="llamacpp", footprint_bytes=effective_bytes, resident_key=alias, chat=handle,
            )
            if isinstance(res, dict) and res.get("error"):
                queue.put_nowait(("fail", "queue_or_runtime"))
        except Exception as exc:
            queue.put_nowait(("fail", f"queue_{type(exc).__name__}"))
        finally:
            queue.put_nowait(("done", None))

    job_task = asyncio.ensure_future(_voice_stream_job())
    fails: list[str] = []
    async for item in _drain(queue, fails, stream=stream):
        yield item
    await job_task
    if fails and not stream.emitted:
        stream._fail(fails[0])


async def _drain(queue: asyncio.Queue, fails: list[str] | None = None, stream: VoiceStream | None = None):
    while True:
        kind, value = await queue.get()
        if kind == "done":
            return
        if kind == "fail":
            if fails is not None:
                fails.append(str(value))
            continue
        if kind == "tool":
            if stream is not None:
                stream.add_tool_deltas(value)
            continue
        yield value


def _fast_stream_sync(
    messages: list[dict],
    max_tokens: int,
    timeout: float,
    loop,
    queue: asyncio.Queue,
    target: tuple,
) -> None:
    """Worker thread: POST stream=true to the dedicated fast voice llama-server."""
    def put(item):
        loop.call_soon_threadsafe(queue.put_nowait, item)

    url, headers, session, alias = target
    body = {
        "model": alias,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": 0.6,
        "top_p": 0.95,
        "stream": True,
    }
    try:
        resp = session.post(
            url, json=body, headers=headers, timeout=timeout, allow_redirects=False, stream=True
        )
        status = int(getattr(resp, "status_code", 0) or 0)
        if status != 200:
            put(("fail", f"fast_http_{status}"))
            return
        for raw in resp.iter_lines():
            if not raw:
                continue
            line = raw.decode("utf-8", "replace").strip() if isinstance(raw, bytes) else str(raw).strip()
            if line.startswith("data:"):
                line = line[5:].strip()
            elif not line.startswith("{"):
                continue
            if line == "[DONE]":
                break
            try:
                obj = json.loads(line)
            except Exception:
                continue
            text = _delta_from_openai_obj(obj)
            if text:
                put(("delta", text))
    except Exception as exc:
        put(("fail", f"fast_{type(exc).__name__}"))
    finally:
        try:
            session.close()
        except Exception:
            pass
        put(("done", None))


async def _try_stream_fast(messages: list[dict], max_tokens: int, stream: VoiceStream):
    """Try streaming from the dedicated fast voice model. Yields deltas on success."""
    from voice import stage_log
    from voice.fast_model import get_fast_voice_server

    server = get_fast_voice_server()
    target = server.get_target()
    if isinstance(target, str):
        # Kick off background load if idle (or cooldown elapsed) and fall back for this turn.
        server.ensure_ready_background()
        stream.fast_fallback_reason = target
        stage_log.event(f"fast voice model unavailable ({target}); falling back to main model")
        return

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    worker = asyncio.ensure_future(
        asyncio.to_thread(_fast_stream_sync, messages, max_tokens, FAST_STREAM_TIMEOUT_S, loop, queue, target)
    )
    fails: list[str] = []
    emitted_local = False
    try:
        async for item in _drain(queue, fails, stream=stream):
            emitted_local = True
            stream.emitted = True
            stream.model_mode = "fast"
            stream.model_name = target[3]
            stream.backend = "fast_llamacpp"
            yield item
    finally:
        try:
            await worker
        except Exception:
            pass

    if not emitted_local:
        reason = fails[0] if fails else "fast_no_tokens"
        stream.fast_fallback_reason = reason
        stage_log.event(f"fast voice model stream failed ({reason}); falling back to main model")


async def stream_voice_reply(
    prompt: str,
    *,
    user_id: int | None = None,
    max_completion_tokens: int | None = None,
    extra_system: str | None = None,
    state: VoiceStream | None = None,
    voice_model: str = "main",
    tools: list | None = None,
    images: list | None = None,
    include_tool_note: bool = True,
) -> AsyncIterator[str]:
    """Yield reply text deltas from the dedicated fast voice model or the main backend.

    `tools` is only passed on a gated voice turn (voice.voice_tools). With no
    tools and no images the request is built exactly as before.
    """
    stream = state if state is not None else VoiceStream()
    from core import client as c
    from core.safety import MinorsBlocked

    try:
        messages, budget, visible, backend, model = _prepare(
            prompt, user_id, max_completion_tokens, extra_system, tools=tools, images=images,
            include_tool_note=include_tool_note,
        )
    except MinorsBlocked:
        stream._fail("blocked")
        return
    except Exception as exc:
        stream._fail(f"prepare_{type(exc).__name__}")
        return

    if tools:
        stream.tools_offered = True
        stream._tools = list(tools)
    try:
        async for d in _stream_body(
            prompt, messages, budget, visible, backend, model, stream, voice_model, tools, images
        ):
            yield d
    finally:
        if stream.tools_offered:
            stream.finish_tool_calls()


async def _stream_body(prompt, messages, budget, visible, backend, model, stream, voice_model, tools, images):
    from core import client as c

    if images:
        # The streaming transports do not carry pictures; the caller uses the
        # non-streaming generate_voice_reply, which does.
        stream._fail("media")
        return
    if str(voice_model or "").strip().lower() == "fast" and not tools:
        fast_messages = await c._outgoing_messages_async(messages)
        async for d in _try_stream_fast(fast_messages, visible, stream):
            yield d
        if stream.emitted:
            return

    stream.model_mode = "main"
    stream.model_name = str(model or "")
    stream.backend = backend
    try:
        async for d in _dispatch(prompt, messages, budget, backend, model, stream):
            yield d
    finally:
        if not stream.emitted and not stream.fallback and not (stream.tools_offered and stream._tool_acc):
            stream.fallback = True
            stream.reason = stream.reason or "no_tokens"


async def _dispatch(prompt, messages, budget, backend, model, stream):
    from core import client as c
    from core.safety import MinorsBlocked

    try:
        if backend == "cloud":
            async for d in _stream_groq(messages, model, budget, stream):
                yield d
            return
        if c._needs_key(backend) and not c._api_key():
            stream._fail("no_key")
            return
        if c._model_must_be_saved(backend) and not (model or "").strip():
            stream._fail("no_model")
            return
        try:
            payload = await c._build_payload(messages, model, max_tokens=budget, temperature=0.7)
        except MinorsBlocked:
            stream._fail("blocked")
            return
        if stream.tools_offered and getattr(stream, "_tools", None):
            payload["tools"] = list(stream._tools)
        if backend == "llamacpp" and not c._reasoning_for(payload) and c._thinks_anyway(model):
            c._think_in_tags(payload)
        if backend == "llamacpp":
            async for d in _stream_llamacpp(payload, stream):
                stream.emitted = True
                yield d
            return
        url = c._api_url()
        send_url, body = c._ollama_request(url, payload)
        native = backend == "ollama" and send_url != url and "/api/chat" in str(send_url)
        body = dict(body)
        body["stream"] = True
        headers = dict(c._headers())
        if backend == "ollama":
            # local queue: keep ordering with other local jobs by not bypassing it
            async for d in _queued_ollama(url, send_url, body, headers, native, stream):
                yield d
            return
        async for d in _stream_http(send_url, body, headers, native, stream):
            yield d
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        stream._fail(f"stream_{type(exc).__name__}")


async def _queued_ollama(url, send_url, body, headers, native, stream):
    try:
        from core import local_queue
    except Exception:
        local_queue = None
    if local_queue is None:
        async for d in _stream_http(send_url, body, headers, native, stream):
            yield d
        return
    queue: asyncio.Queue = asyncio.Queue()

    async def direct():
        try:
            async for d in _stream_http(send_url, body, headers, native, stream):
                queue.put_nowait(("delta", d))
        finally:
            queue.put_nowait(("done", None))
        return {}

    async def _voice_ollama_stream_job():
        try:
            await local_queue.run_local(
                url, str(body.get("model") or ""), direct, label="chat",
                run_timeout=STREAM_TIMEOUT_S * 3 + 30,
            )
        except Exception as exc:
            queue.put_nowait(("fail", f"queue_{type(exc).__name__}"))
        finally:
            queue.put_nowait(("done", None))

    task = asyncio.ensure_future(_voice_ollama_stream_job())
    fails: list[str] = []
    async for d in _drain(queue, fails):
        stream.emitted = True
        yield d
    await task
    if fails and not stream.emitted:
        stream._fail(fails[0])
