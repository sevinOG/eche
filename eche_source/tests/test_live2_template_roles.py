"""llama.cpp wire messages: one leading system message, alternating turns (Qwen template raised HTTP 500)."""

from __future__ import annotations

import jinja2
import pytest

from core.providers import llamacpp
from core.providers.template_roles import normalize, system_count_ok
from core.safety import SAFETY_FOOTER, USER_GUARD, chat_footer, prepare_llm_messages

# The parts of the Qwen3 template that raised live, plus a strict alternation rule.
QWEN_LIKE = """
{%- for message in messages %}
  {%- if message.role == 'system' and not loop.first %}
    {{- raise_exception('System message must be at the beginning.') }}
  {%- endif %}
  {{- '<|im_start|>' + message.role + '\\n' + (message.content if message.content is string else '[parts]') + '<|im_end|>\\n' }}
{%- endfor %}
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}
"""

STRICT_ALTERNATION = """
{%- set ns = namespace(last='') %}
{%- for message in messages %}
  {%- if message.role == 'system' and not loop.first %}{{ raise_exception('system not first') }}{%- endif %}
  {%- if message.role in ['user', 'assistant'] and message.role == ns.last %}{{ raise_exception('roles must alternate') }}{%- endif %}
  {%- if message.role in ['user', 'assistant'] %}{%- set ns.last = message.role %}{%- endif %}
  {{- message.role + ': ' + (message.content if message.content is string else '[parts]') + '\\n' }}
{%- endfor %}
"""


def _render(template, messages):
    env = jinja2.Environment()

    def raise_exception(msg):
        raise jinja2.TemplateError(msg)

    env.globals["raise_exception"] = raise_exception
    return env.from_string(template).render(messages=messages, add_generation_prompt=True)


_LATE = "Late system note."


def _eche_messages():
    """A chat list with a late system message (chat has no footer since
    2026-11-30, but a caller can still add a system note after the turn)."""
    return prepare_llm_messages([
        {"role": "system", "content": "You are Eche."},
        {"role": "user", "content": "=== MOST RECENT MESSAGE ===\nana: hi"},
        {"role": "system", "content": _LATE},
    ])


def test_prepared_chat_has_no_footer_or_guard():
    rows = prepare_llm_messages([
        {"role": "system", "content": chat_footer()},
        {"role": "system", "content": "You are Eche."},
        {"role": "user", "content": "ana: hi"},
        {"role": "user", "content": USER_GUARD},
        {"role": "system", "content": SAFETY_FOOTER},
    ])
    assert rows == [
        {"role": "system", "content": "You are Eche."},
        {"role": "user", "content": "ana: hi"},
    ]


def test_raw_eche_messages_break_a_qwen_template():
    with pytest.raises(jinja2.TemplateError):
        _render(QWEN_LIKE, _eche_messages())


@pytest.mark.parametrize("template", [QWEN_LIKE, STRICT_ALTERNATION])
def test_normalized_messages_render(template):
    out = normalize(_eche_messages())
    assert system_count_ok(out)
    assert out[0]["role"] == "system"
    text = _render(template, out)
    # Nothing dropped, order kept, and no footer or guard added.
    assert text.index("You are Eche.") < text.index("ana: hi") < text.index(_LATE)
    assert chat_footer() not in text
    assert USER_GUARD not in text


def test_prefill_stays_last_and_renders():
    rows = _eche_messages() + [{"role": "assistant", "content": "<think>\n\n</think>\n\n"}]
    out = normalize(rows)
    assert out[-1] == {"role": "assistant", "content": "<think>\n\n</think>\n\n"}
    assert [m["role"] for m in out] == ["system", "user", "assistant"]
    _render(QWEN_LIKE, out)
    _render(STRICT_ALTERNATION, out)


def test_mid_system_after_assistant_goes_to_the_next_user_turn():
    rows = [
        {"role": "system", "content": "A"},
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "system", "content": "memory note"},
        {"role": "user", "content": "u2"},
        {"role": "user", "content": "u3"},
    ]
    out = normalize(rows)
    assert [m["role"] for m in out] == ["system", "user", "assistant", "user"]
    assert out[3]["content"] == "memory note\n\nu2\n\nu3"


def test_tool_turns_and_images_are_kept():
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    rows = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": [{"type": "text", "text": "look"}, image]},
        {"role": "user", "content": "and this"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function",
                                                               "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "1", "content": "result"},
        {"role": "assistant", "content": "done"},
    ]
    out = normalize(rows)
    assert [m["role"] for m in out] == ["system", "user", "assistant", "tool", "assistant"]
    assert image in out[1]["content"]
    assert {"type": "text", "text": "and this"} in out[1]["content"]
    assert out[2]["tool_calls"]


def test_wire_body_normalizes_and_keeps_no_private_keys():
    body = llamacpp._wire_body({"messages": _eche_messages(), "_secret": "x", "reasoning_effort": "none"},
                               model="alias")
    assert system_count_ok(body["messages"])
    assert "_secret" not in body and "reasoning_effort" not in body
    assert body["model"] == "alias"


def test_only_system_text_becomes_one_system():
    out = normalize([{"role": "system", "content": SAFETY_FOOTER}, {"role": "system", "content": "x"}])
    assert out == [{"role": "system", "content": SAFETY_FOOTER + "\n\nx"}]
