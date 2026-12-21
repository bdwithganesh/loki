"""Generate GLM-5.3-Flash chat-template golden renders with the reference
copies of the embedded template (this fixture's .jinja file) and the
transformers-compatible `tojson` filter (json.dumps, ensure_ascii=False).

Run with Python 3 + jinja2 (loopcontrols extension) + regex-free stdlib.
"""

import json
import os
import sys

import jinja2


def tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(
        value,
        ensure_ascii=ensure_ascii,
        indent=indent,
        separators=separators,
        sort_keys=sort_keys,
    )


def render(env, template, messages, add_generation_prompt=True, tools=None, **extra):
    ctx = {
        "messages": messages,
        "add_generation_prompt": add_generation_prompt,
    }
    if tools is not None:
        ctx["tools"] = tools
    ctx.update(extra)
    return env.from_string(template).render(**ctx)


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather — café 世界",
            "strict": True,
            "defer_loading": False,
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    },
    {
        "name": "搜索",
        "description": 'Search <web> & "quoted"',
        "defer_loading": True,
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
    },
]


def build_cases():
    cases = []

    def add(name, messages, expected_extra=None, **ctx):
        extra = {}
        for key in ("reasoning_effort", "clear_thinking"):
            if key in ctx:
                extra[key] = ctx.pop(key)
        case = {"name": name, "messages": messages, "expected": expected_extra}
        options = {"add_generation_prompt": True}
        for key in ("add_generation_prompt", "tools"):
            if key in ctx:
                options[key] = ctx.pop(key)
        case.update(options)
        if extra:
            case["extra"] = extra
        if ctx:
            raise AssertionError(f"unhandled context keys: {ctx}")
        cases.append(case)

    add(
        "r1_basic_default_max",
        [{"role": "user", "content": "Hi, 2+2?"}],
    )
    add(
        "r2_system_history_high",
        [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi"},
            {
                "role": "assistant",
                "content": "Hello!",
                "reasoning_content": "The user greets me.",
            },
            {"role": "user", "content": "2+2?"},
        ],
        reasoning_effort="high",
    )
    add(
        "r3_clear_thinking_keeps_only_after_last_user",
        [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!", "reasoning_content": "think1"},
            {"role": "user", "content": "again"},
            {"role": "assistant", "content": "ok", "reasoning_content": "think2"},
            {"role": "user", "content": "last"},
        ],
        clear_thinking=True,
    )
    add(
        "r4_tools_low_with_skipped_and_omitted_keys",
        [{"role": "user", "content": "Weather in Paris? 你好"}],
        tools=TOOLS,
        reasoning_effort="low",
    )
    add(
        "r5_tool_call_arguments_and_result",
        [
            {"role": "user", "content": "Weather?"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Need weather.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": {
                                "city": "Paris",
                                "nested": {"b": 2, "a": [1, 2, 3], "note": "café"},
                                "num": 3.5,
                                "flag": True,
                                "none": None,
                            },
                        },
                    }
                ],
            },
            {"role": "tool", "content": "Sunny 20C", "tool_call_id": "call_1"},
            {"role": "user", "content": "Thanks"},
        ],
        tools=TOOLS,
        reasoning_effort="high",
    )
    add(
        "r6_tool_results_sorted_to_call_order",
        [
            {"role": "user", "content": "Do both"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "a",
                        "type": "function",
                        "function": {"name": "f", "arguments": {"k": "v"}},
                    },
                    {
                        "id": "b",
                        "type": "function",
                        "function": {"name": "g", "arguments": {}},
                    },
                ],
            },
            {"role": "tool", "content": "B", "tool_call_id": "b"},
            {"role": "tool", "content": "A", "tool_call_id": "a"},
        ],
    )
    add(
        "r7_tool_results_keep_order_when_unmatched_or_duplicate",
        [
            {"role": "user", "content": "Do both"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "a",
                        "type": "function",
                        "function": {"name": "f", "arguments": {}},
                    },
                    {
                        "id": "b",
                        "type": "function",
                        "function": {"name": "g", "arguments": {}},
                    },
                ],
            },
            {"role": "tool", "content": "B", "tool_call_id": "b"},
            {"role": "tool", "content": "A", "tool_call_id": "a"},
            {"role": "tool", "content": "extra", "tool_call_id": "zzz"},
        ],
    )
    add(
        "r8_inline_think_split_and_trim",
        [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "inner</think>  final answer  "},
            {"role": "user", "content": "q2"},
            {
                "role": "assistant",
                "content": "part1 <|begin_of_image|><|image|> part2",
                "reasoning_content": "r",
            },
            {"role": "assistant", "content": "a<thinkb<thinkc</thinkd</thinke"},
        ],
        add_generation_prompt=False,
    )
    add(
        "r9_clear_thinking_without_reasoning_closes_think",
        [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!", "reasoning_content": "old"},
            {"role": "user", "content": "next"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "x",
                        "function": {
                            "name": "get_weather",
                            "arguments": {"city": "Rome"},
                        },
                    }
                ],
            },
            {"role": "tool", "content": "Rain", "tool_call_id": "x"},
        ],
        add_generation_prompt=True,
        tools=TOOLS,
        clear_thinking=True,
    )
    add(
        "r10_reasoning_effort_invalid_falls_back_to_max",
        [
            {"role": "developer", "content": "ignored role"},
            {"role": "user", "content": "u"},
        ],
        reasoning_effort="medium",
        add_generation_prompt=False,
    )
    add(
        "r11_reasoning_effort_high_and_tools_whitespace",
        [{"role": "user", "content": "u"}],
        reasoning_effort="high",
        tools=[{"type": "function", "function": {"name": "only", "parameters": {}}}],
        add_generation_prompt=False,
    )
    add(
        "r12_tool_calls_without_previous_assistant_id_fallback",
        [
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": "a",
                "tool_calls": [{"function": {"name": "f", "arguments": {}}}],
            },
            {"role": "tool", "content": "T1", "tool_call_id": "m1"},
            {"role": "tool", "content": "T2"},
        ],
        tools=TOOLS,
    )
    add(
        "r13_multiple_assistant_tool_calls_no_leading_content",
        [
            {"role": "assistant", "content": " ", "reasoning_content": ""},
            {"role": "user", "content": ""},
        ],
        add_generation_prompt=True,
    )
    add(
        "r14_tools_empty_array_is_falsy",
        [{"role": "user", "content": "u"}],
        tools=[],
    )
    add(
        "r15_clear_thinking_without_user_keeps_reasoning",
        [
            {"role": "assistant", "content": "answer", "reasoning_content": "kept"},
        ],
        clear_thinking=True,
    )
    return cases


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    template = open(
        os.path.join(here, "..", "glm5_next_chat_template.jinja"), encoding="utf-8"
    ).read().replace("\r\n", "\n")
    env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = tojson
    cases = build_cases()
    out = {"template_bytes": len(template.encode("utf-8")), "cases": []}
    for case in cases:
        rendered = render(
            env,
            template,
            case["messages"],
            add_generation_prompt=case["add_generation_prompt"],
            tools=case.get("tools"),
            **case.get("extra", {}),
        )
        entry = dict(case)
        entry["expected"] = rendered
        out["cases"].append(entry)
    dest = os.path.join(here, "chat_goldens.json")
    with open(dest, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"wrote {dest}: {len(cases)} cases, template {out['template_bytes']} bytes")


if __name__ == "__main__":
    main()
