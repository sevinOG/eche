# Agentic thread worker: research loop, segmented video, stop rules, safety,
# announce-first, and the 4096-token prompt budget. Mocks only. No Discord
# network, no llama-server, no real generation. Placeholder bytes only.
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest import mock

import pytest

import core.tools_web_search  # noqa: F401
from core import announce as A
from core import thread_worker as W
from core import tools as T
from core.tools import ToolContext, ToolResult


PLACEHOLDER = b"eche-segment-placeholder-bytes"


class FakeThread:
    def __init__(self):
        self.posts: list[str] = []
        self.files: list[tuple] = []

    async def send(self, content=None, file=None, **_kw):
        if file is not None:
            self.files.append((content, getattr(file, "filename", "")))
        if content:
            self.posts.append(content)


def _turn(reply, cut=False):
    return SimpleNamespace(reply=reply, cut=cut, quota=False, tool_calls=[])


def _ctx(content="open a thread"):
    channel = SimpleNamespace(id=42, send=mock.AsyncMock())
    message = SimpleNamespace(
        id=7,
        content=content,
        author=SimpleNamespace(id=3, name="speaker", bot=False),
        guild=SimpleNamespace(id=9),
        channel=channel,
        reference=None,
    )
    return ToolContext(bot=SimpleNamespace(user=SimpleNamespace(id=1)), message=message)


def _run(coro):
    return asyncio.run(coro)


@pytest.fixture(autouse=True)
def _reset():
    A.reset_for_tests()
    W.reset_prompts()
    yield
    A.reset_for_tests()
    W.reset_prompts()


def test_research_runs_several_searches_and_ends_with_a_sourced_summary():
    ctx = _ctx("open a thread and research the 1969 moon landing")
    thread = FakeThread()
    queries: list[str] = []

    async def fake_tool(_ctx, name, arguments):
        assert name == "web_search"
        query = arguments["query"]
        queries.append(query)
        n = len(queries)
        return ToolResult(
            text=(
                f"Apollo 11 landed in 1969, note {n}.\n"
                f"Sources:\n1. NASA — https://nasa.gov/apollo-{n}"
            ),
            fence=False,
            ran=True,
            name="web_search",
        )

    replies = [
        _turn("NEXT: Apollo 11 crew names"),
        _turn("ENOUGH"),
        _turn(
            "Apollo 11 landed in 1969. Sources: NASA https://nasa.gov/apollo-1 "
            "and NASA https://nasa.gov/apollo-2."
        ),
    ]
    plan = (
        "Kind: research\n"
        "Goal: the 1969 moon landing\n"
        "Done when: a sourced summary is posted\n"
        "Steps:\n"
        "1. search: Apollo 11 moon landing — done when: notes found\n"
        "2. search: Apollo 11 crew — done when: enough to answer\n"
        "3. summarize: sourced summary — done when: posted\n"
    )
    with mock.patch.object(W, "call_tool", fake_tool), \
            mock.patch("core.client.call_groq_turn", mock.AsyncMock(side_effect=replies)):
        body = _run(W.run_worker(ctx, thread, plan, ["Apollo 11 moon landing"], "research the 1969 moon landing"))

    assert len(queries) >= 2
    assert queries[0]
    assert "Sources:" in body or "nasa.gov" in body.casefold()
    assert any("Apollo 11 landed" in post for post in thread.posts)
    assert thread.posts[-1].startswith("Apollo 11") or "Summary:" in thread.posts[-1] or "nasa.gov" in thread.posts[-1]


def test_long_video_generates_n_segments_in_order_and_stitches_once():
    ctx = _ctx("open a thread and make a long video of a red paper boat")
    thread = FakeThread()
    order: list[str] = []
    held_n = {"n": 0}

    async def fake_tool(inner, name, arguments):
        assert name == "asset"
        assert arguments.get("kind") == "video"
        assert arguments.get("from_thread") is True
        assert arguments.get("hold") is True
        held_n["n"] += 1
        order.append(arguments["prompt"])
        inner._thread_held_asset = SimpleNamespace(
            data=PLACEHOLDER + bytes([held_n["n"]]),
            filename=f"seg{held_n['n']}.mp4",
            mime="video/mp4",
            mode="video",
        )
        return ToolResult(text=arguments["prompt"][:40], fence=False, quiet=True, ran=True, name="asset")

    stitches = []

    async def fake_stitch(blobs, suffix=".mp4"):
        stitches.append(list(blobs))
        return b"joined-placeholder"

    plan = (
        "Kind: video\n"
        "Goal: a red paper boat on a pond\n"
        "Done when: one joined video is posted\n"
        "Style: cinematic dusk, red paper boat\n"
        "Steps:\n"
        "1. video: the boat is folded — done when: segment checked\n"
        "2. video: the boat is set on the pond — done when: segment checked\n"
        "3. video: the boat drifts away — done when: segment checked\n"
        "4. stitch: join segments in order — done when: one file posted\n"
    )
    with mock.patch.object(W, "call_tool", fake_tool), \
            mock.patch.object(W, "stitch_segments", fake_stitch):
        body = _run(W.run_worker(
            ctx, thread, plan, [],
            "make a long video of a red paper boat",
        ))

    assert held_n["n"] == 3
    assert len(order) == 3
    assert "Segment 1 of 3" in order[0]
    assert "Segment 2 of 3" in order[1]
    assert "Segment 3 of 3" in order[2]
    assert all("cinematic dusk" in prompt for prompt in order)
    assert len(stitches) == 1
    assert len(stitches[0]) == 3
    assert thread.files and thread.files[-1][1] == "thread.mp4"
    assert "Segment 1 of 3 ready." in thread.posts
    assert "Segment 3 of 3 ready." in thread.posts
    assert body


def test_chat_only_padding_stops_without_filler_posts():
    ctx = _ctx("open a thread and write a short story")
    thread = FakeThread()
    plan = (
        "1. Introduce the narrator and his talking vintage car, and the garage at night.\n"
        "2. Describe how their banter turns into flirting under the hood light.\n"
        "3. End with the two of them driving off at dawn."
    )
    replies = [_turn("Sure, I'll start writing that for you.")] * 8
    with mock.patch("core.client.call_groq_turn", mock.AsyncMock(side_effect=replies)):
        body = _run(W.run_worker(ctx, thread, plan, [], "write a short story"))
    assert body == ""
    assert thread.posts == []
    assert not any("Sure, I'll start" in (post or "") for post in thread.posts)


def test_step_and_time_cap_give_a_partial_result():
    ctx = _ctx("open a thread and research deep sea vents")
    thread = FakeThread()
    calls = {"n": 0}

    async def fake_tool(_ctx, name, arguments):
        calls["n"] += 1
        return ToolResult(
            text=f"Vent note {calls['n']}.\nSources:\n1. NOAA — https://noaa.gov/vents",
            fence=False, ran=True, name=name,
        )

    plan = (
        "Kind: research\nGoal: deep sea vents\nDone when: sourced summary\n"
        "Steps:\n1. search: deep sea vents\n2. search: vent chemistry\n3. summarize: summary\n"
    )
    ticks = iter([0.0, 0.0, 1.0, 999.0, 999.0, 999.0, 999.0, 999.0])

    async def main():
        loop = asyncio.get_running_loop()
        with mock.patch.object(loop, "time", lambda: next(ticks, 999.0)), \
                mock.patch.object(W, "call_tool", fake_tool), \
                mock.patch.object(W, "_deadline_for", lambda _kind: 50.0), \
                mock.patch("core.client.call_groq_turn", mock.AsyncMock(return_value=_turn("NEXT: more"))):
            return await W.run_worker(ctx, thread, plan, [], "research deep sea vents")

    body = asyncio.run(main())
    assert calls["n"] >= 1
    assert calls["n"] < W.RESEARCH_SEARCH_CAP + 2
    assert "partial" in body.casefold() or any("partial" in (p or "").casefold() for p in thread.posts)


def test_safety_block_on_segment_k_stops_and_does_not_stitch():
    ctx = _ctx("open a thread and make a long video of a red paper boat")
    thread = FakeThread()
    made = {"n": 0}
    stitches = []

    async def fake_tool(inner, name, arguments):
        made["n"] += 1
        if made["n"] == 2:
            return ToolResult(
                text="Nope. Not going there.",
                fence=False,
                ran=True,
                name="asset",
                status="safety_block",
                outcome="refusal",
            )
        inner._thread_held_asset = SimpleNamespace(
            data=PLACEHOLDER, filename="seg.mp4", mime="video/mp4", mode="video",
        )
        return ToolResult(text="ok", fence=False, quiet=True, ran=True, name="asset")

    async def fake_stitch(blobs, suffix=".mp4"):
        stitches.append(blobs)
        return b"joined"

    plan = (
        "Kind: video\nGoal: a red paper boat\nDone when: joined\nStyle: dusk boat\n"
        "Steps:\n1. video: fold\n2. video: pond\n3. video: drift\n4. stitch: join\n"
    )
    with mock.patch.object(W, "call_tool", fake_tool), \
            mock.patch.object(W, "stitch_segments", fake_stitch):
        body = _run(W.run_worker(ctx, thread, plan, [], "make a long video of a red paper boat"))

    assert made["n"] == 2
    assert stitches == []
    assert thread.files == []
    assert body == "Nope. Not going there."
    assert thread.posts[-1] == "Nope. Not going there."


def test_announce_first_holds_for_each_nested_tool_call():
    order: list[str] = []
    channel_events: list[tuple] = []

    class Recorder:
        id = 77
        guild = SimpleNamespace(id=2)

        async def send(self, text, **_kw):
            channel_events.append(("announce", text))
            return SimpleNamespace(id=1)

    channel = Recorder()
    message = SimpleNamespace(
        id=11, content="open a thread and research parks",
        author=SimpleNamespace(id=4, bot=False),
        guild=SimpleNamespace(id=5), channel=channel, reference=None,
    )
    ctx = ToolContext(bot=SimpleNamespace(user=SimpleNamespace(id=1)), message=message)
    original = T._TOOLS["web_search"]

    async def handler(_ctx, arguments):
        order.append("impl")
        channel_events.append(("impl", arguments.get("query")))
        return ToolResult(
            text=f"notes for {arguments.get('query')}\nSources:\n1. Parks — https://parks.example",
            fence=False, ran=True,
        )

    real_announce = A.announce_tool_use

    async def watch_announce(*args, **kwargs):
        order.append("announce")
        return await real_announce(*args, **kwargs)

    T._TOOLS["web_search"] = type(original)(
        name=original.name,
        description=original.description,
        handler=handler,
        parameters=original.parameters,
        access=original.access,
        available=original.available,
    )
    thread = FakeThread()
    plan = (
        "Kind: research\nGoal: parks\nDone when: summary\n"
        "Steps:\n1. search: city parks\n2. search: park hours\n3. summarize: summary\n"
    )
    try:
        with mock.patch.object(T, "default_tools_enabled", return_value=True), \
                mock.patch.object(T, "tool_prompt_enabled", return_value=True), \
                mock.patch.object(T, "_audit_tool"), \
                mock.patch("core.announce.announce_tool_use", watch_announce), \
                mock.patch("core.client.call_groq_turn", mock.AsyncMock(side_effect=[
                    _turn("NEXT: park hours"),
                    _turn("ENOUGH"),
                    _turn("Parks notes. Sources: https://parks.example"),
                ])):
            _run(W.run_worker(ctx, thread, plan, [], "research parks"))
    finally:
        T._TOOLS["web_search"] = original

    # Channel cooldown may skip a repeated Discord line; execute() still
    # calls announce_tool_use before every handler. Record that order.
    # (The recorder still saw the first line.)
    announces = [i for i, event in enumerate(channel_events) if event[0] == "announce"]
    impls = [i for i, event in enumerate(channel_events) if event[0] == "impl"]
    impl_count = order.count("impl")
    assert impl_count >= 2
    # Each handler is immediately preceded by an announce for that invocation.
    for i, item in enumerate(order):
        if item == "impl":
            assert i > 0 and order[i - 1] == "announce", order
    assert order.count("announce") >= impl_count


def test_each_step_prompt_stays_within_the_4096_budget():
    ctx = _ctx("open a thread and research volcanic lightning")
    thread = FakeThread()

    async def fake_tool(_ctx, name, arguments):
        blob = ("long finding about volcanic lightning. " * 80) + "\nSources:\n1. USGS — https://usgs.gov"
        return ToolResult(text=blob, fence=False, ran=True, name=name)

    plan = (
        "Kind: research\nGoal: volcanic lightning\nDone when: sourced summary\n"
        "Steps:\n1. search: volcanic lightning\n2. search: volcanic lightning causes\n"
        "3. summarize: summary\n"
    )
    with mock.patch.object(W, "call_tool", fake_tool), \
            mock.patch("core.client.call_groq_turn", mock.AsyncMock(side_effect=[
                _turn("NEXT: volcanic lightning causes"),
                _turn("ENOUGH"),
                _turn("Volcanic lightning happens in ash plumes. Sources: USGS https://usgs.gov"),
            ])):
        _run(W.run_worker(ctx, thread, plan, [], "research volcanic lightning " + ("detail " * 80)))

    assert W.STEP_PROMPTS, "worker recorded no step prompts"
    for prompt in W.STEP_PROMPTS:
        assert W.prompt_within_budget(prompt), (len(prompt), W.estimate_tokens(prompt), prompt[:200])
        assert W.estimate_tokens(prompt) < W.CTX_TOKENS
        assert len(prompt) <= W.STEP_CHAR_BUDGET

    huge = W.step_prompt(
        W.ThreadState(
            plan=W.fallback_plan("research " + ("storm " * 200)),
            assignment="research " + ("storm " * 200),
            findings=["finding " * 200] * 6,
            last_result="result " * 400,
            queries=["query " * 40] * 5,
        ),
        "Write the sourced summary. " + ("extra " * 80),
    )
    assert W.prompt_within_budget(huge)
    combined = W.system_and_user("execute", huge)
    assert W.prompt_within_budget(combined)
    assert W.estimate_tokens(combined) < W.CTX_TOKENS


def test_nested_asset_hold_skips_chat_decline_and_keeps_safety_gate():
    from core import tools_asset as TA
    from core.imagine import AssetFile

    message = SimpleNamespace(
        content="open a thread about tides",
        author=SimpleNamespace(id=8),
        guild=SimpleNamespace(id=9),
        channel=SimpleNamespace(id=10),
        reference=None,
    )
    ctx = ToolContext(bot=SimpleNamespace(), message=message)
    ran = mock.AsyncMock(return_value=AssetFile(
        data=PLACEHOLDER, filename="seg.mp4", mime="video/mp4", mode="video",
    ))
    with mock.patch.object(TA, "refuse_speaker", lambda *a, **k: (k["out"].update(mode="sfw", owner=False) or None)), \
            mock.patch.object(TA, "run_asset", ran), \
            mock.patch.object(TA, "api_key", lambda: "key"), \
            mock.patch.object(TA, "require_owner_review", mock.AsyncMock(side_effect=lambda r, **k: r)), \
            mock.patch.object(TA, "confirm_asset_delivery", lambda *a, **k: None), \
            mock.patch.object(TA, "require_enabled", lambda *a, **k: None), \
            mock.patch.object(TA, "_post", mock.AsyncMock()) as posted, \
            mock.patch("core.asset_source.source_from_reply", mock.AsyncMock(return_value=None)), \
            mock.patch("core.asset_review.audit_posted", lambda **k: None), \
            mock.patch.object(TA, "plan_asset", return_value=SimpleNamespace(mode="video", prompt="a red paper boat at dusk")):
        result = _run(TA.make_asset(ctx, {
            "prompt": "a red paper boat at dusk",
            "kind": "video",
            "from_thread": True,
            "hold": True,
        }))
    assert result.quiet
    posted.assert_not_called()
    assert getattr(ctx, "_thread_held_asset", None) is not None
    ran.assert_awaited()

    blocked = _run(TA.make_asset(ctx, {
        "prompt": "a toddler on a beach",
        "kind": "video",
        "from_thread": True,
        "hold": True,
    }))
    assert blocked.status == "safety_block"
    assert blocked.text == "Nope. Not going there."
    assert blocked.quiet


_FOUR_STEP_PLAN = (
    "Kind: video\n"
    "Goal: a red paper boat\n"
    "Done when: joined\n"
    "Style: dusk boat\n"
    "Steps:\n"
    "1. video: fold\n"
    "2. video: pond\n"
    "3. video: drift\n"
    "4. video: sunset\n"
    "5. stitch: join\n"
)


def test_explicit_segment_count_honors_the_users_number():
    assert W.segment_count("create a 3 part video series") == 3
    assert W.segment_count("make a three parts video") == 3
    assert W.segment_count("a 3 segments film") == 3
    assert W.segment_count("a 5-part series about a boat") == 5
    assert W.segment_count("make a long video of a red paper boat") == W.VIDEO_SEGMENT_DEFAULT
    assert W.explicit_segment_count("make a long video of a red paper boat") is None


def test_three_part_ask_makes_three_segments_even_if_the_plan_has_four():
    ctx = _ctx("make a thread and create a 3 part video series of a red paper boat")
    thread = FakeThread()
    made = {"n": 0}

    async def fake_tool(inner, name, arguments):
        made["n"] += 1
        inner._thread_held_asset = SimpleNamespace(
            data=PLACEHOLDER + bytes([made["n"]]),
            filename=f"seg{made['n']}.mp4",
            mime="video/mp4",
            mode="video",
        )
        return ToolResult(text="ok", fence=False, quiet=True, ran=True, name="asset")

    async def fake_stitch(blobs, suffix=".mp4"):
        return b"joined-placeholder"

    with mock.patch.object(W, "call_tool", fake_tool), \
            mock.patch.object(W, "stitch_segments", fake_stitch):
        _run(W.run_worker(
            ctx, thread, _FOUR_STEP_PLAN, [],
            "create a 3 part video series of a red paper boat",
        ))

    assert made["n"] == 3
    assert "Segment 1 of 3 ready." in thread.posts
    assert "Segment 3 of 3 ready." in thread.posts
    assert not any("of 4" in (post or "") for post in thread.posts)


def test_blocked_segment_is_never_reported_ready_and_stops_the_job():
    from core.asset_safety import AGE_CHECK_REFUSAL

    ctx = _ctx("make a thread and create a 3 part video series")
    thread = FakeThread()
    made = {"n": 0}
    stitches = []

    async def fake_tool(inner, name, arguments):
        made["n"] += 1
        # A leftover file must not turn a failed check into "ready".
        inner._thread_held_asset = SimpleNamespace(
            data=PLACEHOLDER, filename="seg.mp4", mime="video/mp4", mode="video",
        )
        return ToolResult(
            text=AGE_CHECK_REFUSAL,
            fence=False,
            quiet=True,
            ran=True,
            name="asset",
            status="safety_block",
            outcome="refusal",
        )

    async def fake_stitch(blobs, suffix=".mp4"):
        stitches.append(blobs)
        return b"joined"

    with mock.patch.object(W, "call_tool", fake_tool), \
            mock.patch.object(W, "stitch_segments", fake_stitch):
        body = _run(W.run_worker(
            ctx, thread, _FOUR_STEP_PLAN, [],
            "create a 3 part video series of a red paper boat",
        ))

    assert made["n"] == 1
    assert stitches == []
    assert thread.files == []
    assert body == AGE_CHECK_REFUSAL
    assert thread.posts == [AGE_CHECK_REFUSAL]
    assert not any("ready" in (post or "").casefold() for post in thread.posts)


class _Channel:
    def __init__(self, channel_id):
        self.id = channel_id
        self.guild = SimpleNamespace(id=2)
        self.sent: list[str] = []

    async def send(self, content=None, file=None, **_kw):
        if content:
            self.sent.append(content)
        return SimpleNamespace(id=1)


def test_thread_step_announces_stay_in_the_thread_once_per_call():
    parent = _Channel(42)
    thread = _Channel(99)
    message = SimpleNamespace(
        id=11,
        content="open a thread and research parks",
        author=SimpleNamespace(id=4, bot=False),
        guild=SimpleNamespace(id=5),
        channel=parent,
        reference=None,
    )
    ctx = ToolContext(bot=SimpleNamespace(user=SimpleNamespace(id=1)), message=message)
    order: list[str] = []
    original_search = T._TOOLS["web_search"]
    original_asset = T._TOOLS["asset"]

    async def search_handler(_ctx, arguments):
        order.append("search")
        return ToolResult(
            text=f"notes for {arguments.get('query')}\nSources:\n1. Parks — https://parks.example",
            fence=False, ran=True,
        )

    async def asset_handler(inner, arguments):
        order.append("asset")
        from core.tools_asset import announce_start

        # Real asset path announces again; dedupe must keep one line.
        await announce_start(parent, "video", ctx=inner)
        inner._thread_held_asset = SimpleNamespace(
            data=PLACEHOLDER, filename="seg.mp4", mime="video/mp4", mode="video",
        )
        return ToolResult(text="ok", fence=False, quiet=True, ran=True, name="asset")

    T._TOOLS["web_search"] = type(original_search)(
        name=original_search.name,
        description=original_search.description,
        handler=search_handler,
        parameters=original_search.parameters,
        access=original_search.access,
        available=original_search.available,
    )
    T._TOOLS["asset"] = type(original_asset)(
        name=original_asset.name,
        description=original_asset.description,
        handler=asset_handler,
        parameters=original_asset.parameters,
        access=original_asset.access,
        available=original_asset.available,
    )
    real_announce = A.announce_tool_use

    async def watch_announce(*args, **kwargs):
        order.append("announce")
        return await real_announce(*args, **kwargs)

    plan = (
        "Kind: research\nGoal: parks\nDone when: summary\n"
        "Steps:\n1. search: city parks\n2. search: park hours\n3. summarize: summary\n"
    )
    try:
        with mock.patch.object(T, "default_tools_enabled", return_value=True), \
                mock.patch.object(T, "tool_prompt_enabled", return_value=True), \
                mock.patch.object(T, "_audit_tool"), \
                mock.patch("core.announce.announce_tool_use", watch_announce), \
                mock.patch("core.client.call_groq_turn", mock.AsyncMock(side_effect=[
                    _turn("NEXT: park hours"),
                    _turn("ENOUGH"),
                    _turn("Parks notes. Sources: https://parks.example"),
                ])):
            _run(W.run_worker(ctx, thread, plan, [], "research parks"))
            # One nested asset call, including the announce_start double path.
            W.bind_thread_destination(ctx, thread)
            _run(W.call_tool(ctx, "asset", {
                "prompt": "a red paper boat", "kind": "video",
                "from_thread": True, "hold": True,
            }))
    finally:
        T._TOOLS["web_search"] = original_search
        T._TOOLS["asset"] = original_asset

    assert parent.sent == []
    search_lines = [line for line in thread.sent if line == "Eche used *search*!"]
    asset_lines = [line for line in thread.sent if line == "Eche used *asset*!"]
    assert len(search_lines) >= 1
    assert len(asset_lines) == 1
    assert order.count("asset") == 1
    for i, item in enumerate(order):
        if item in ("search", "asset"):
            assert i > 0 and order[i - 1] == "announce", order


def test_normal_asset_call_still_announces_in_the_original_channel():
    parent = _Channel(7)
    message = SimpleNamespace(
        id=3, content="draw a red paper boat",
        author=SimpleNamespace(id=4, bot=False),
        guild=SimpleNamespace(id=5), channel=parent, reference=None,
    )
    ctx = ToolContext(bot=SimpleNamespace(user=SimpleNamespace(id=1)), message=message)
    original = T._TOOLS["asset"]

    async def handler(_ctx, _arguments):
        parent.sent.append("impl")
        return ToolResult(text="", quiet=True, ran=True)

    T._TOOLS["asset"] = type(original)(
        name=original.name, description=original.description, handler=handler,
        parameters=original.parameters, access=original.access,
    )
    try:
        with mock.patch.object(T, "default_tools_enabled", return_value=True), \
                mock.patch.object(T, "tool_prompt_enabled", return_value=True), \
                mock.patch.object(T, "_audit_tool"):
            _run(T.execute("asset", {"prompt": "a red paper boat"}, ctx))
    finally:
        T._TOOLS["asset"] = original

    assert parent.sent[0] == "Eche used *asset*!"
    assert "impl" in parent.sent


def test_thread_job_errors_post_in_the_thread_not_the_parent():
    from core.imagine import _FILTERED

    parent = _Channel(42)
    thread = _Channel(99)
    message = SimpleNamespace(
        id=11,
        content="make a thread and create a 3 part video series",
        author=SimpleNamespace(id=4, bot=False),
        guild=SimpleNamespace(id=5),
        channel=parent,
        reference=None,
        reply=mock.AsyncMock(),
    )
    ctx = ToolContext(bot=SimpleNamespace(user=SimpleNamespace(id=1)), message=message)
    made = {"n": 0}

    async def fake_tool(inner, name, arguments):
        made["n"] += 1
        return ToolResult(
            text=_FILTERED,
            fence=False,
            quiet=True,
            ran=True,
            name="asset",
            status="provider_filtered",
            outcome="refusal",
        )

    with mock.patch.object(W, "call_tool", fake_tool), \
            mock.patch.object(W, "stitch_segments", mock.AsyncMock(return_value=b"nope")) as stitch:
        body = _run(W.run_worker(
            ctx, thread, _FOUR_STEP_PLAN, [],
            "create a 3 part video series of a red paper boat",
        ))

    assert made["n"] == 1
    stitch.assert_not_called()
    assert body == _FILTERED
    assert thread.sent == [_FILTERED]
    assert parent.sent == []
    message.reply.assert_not_called()
    assert not any("ready" in (line or "").casefold() for line in thread.sent)


def test_sibling_asset_on_a_thread_ask_does_not_reply_in_the_parent():
    from core import tools_asset as TA

    parent = _Channel(42)
    message = SimpleNamespace(
        content="make a thread and create a 3 part video series",
        author=SimpleNamespace(id=8),
        guild=SimpleNamespace(id=9),
        channel=parent,
        reference=None,
        reply=mock.AsyncMock(),
    )
    ctx = ToolContext(bot=SimpleNamespace(), message=message)
    result = _run(TA.make_asset(ctx, {"prompt": "a red paper boat", "kind": "video"}))
    assert result.declined
    assert parent.sent == []
    message.reply.assert_not_called()
