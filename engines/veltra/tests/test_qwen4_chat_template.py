#!/usr/bin/env python3
"""The built-in Qwen4 chat template against the one the model file carries.

veltra-server renders chats in C++ (engine/chat_template.cpp); an agent's tools, its
assistant tool calls and the tool results must reach the model exactly as the official
template (tests/data/qwen4_chat_template.jinja: GGUF metadata tokenizer.chat_template of
Qwen4-35B-A3B-UD-Q4_K_XL, the text llama.cpp renders with) prints
them, or the model does not see its tools. Each case is rendered by
`veltra-gen --render-chat` (the same request parsing as the server: OpenAI messages,
"tools", tool_calls with JSON-text arguments) and by jinja2 the way transformers runs a
template, and the two texts must be equal.

Run:
    python tests/test_qwen4_chat_template.py [build-dir]
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

import jinja2
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build")

READ = {"type": "function", "function": {
    "name": "read", "description": "Read a file.",
    "parameters": {"type": "object", "properties": {
        "path": {"type": "string", "description": "Absolute path, e.g. \"/tmp/a\"."},
        "limit": {"type": "integer"}, "opts": {"type": "object"}},
        "required": ["path"]}}}
BASH = {"type": "function", "function": {
    "name": "bash", "description": "Run a command. Ünïcode stays as is.",
    "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "number"}}}}}

AGENT_TURNS = [
    {"role": "system", "content": "You are DeepThought.\n"},
    {"role": "user", "content": "  What is in /etc/hostname?  "},
    {"role": "assistant", "content": "Let me look.", "reasoning_content": "\nThe user wants a file.\n",
     "tool_calls": [
         {"id": "c1", "type": "function", "function": {"name": "read", "arguments": json.dumps({"path": "/etc/hostname", "limit": 5})}},
         {"id": "c2", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": "cat /etc/hostname\nuname -a", "timeout": 2.5})}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "hal\n"},
    {"role": "tool", "tool_call_id": "c2", "content": "hal\nLinux hal 7.3.6"},
    {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c3", "type": "function", "function": {"name": "read", "arguments": json.dumps({"path": "/x", "opts": {"a": [1, 2], "b": None}})}}]},
    {"role": "tool", "tool_call_id": "c3", "content": "no such file"},
    {"role": "assistant", "content": "The host is hal."},
    {"role": "user", "content": "Thanks."},
]

CASES = {
    "plain": {"messages": [{"role": "user", "content": "Hi"}]},
    "plain, no thinking": {"messages": [{"role": "user", "content": "Hi"}], "thinking": 0},
    "system": {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]},
    "empty system": {"messages": [{"role": "system", "content": "  "}, {"role": "user", "content": "Hi"}]},
    "tools": {"messages": [{"role": "user", "content": "Hi"}], "tools": [READ, BASH]},
    "tools and system": {"messages": AGENT_TURNS[:2], "tools": [READ, BASH]},
    "agent loop": {"messages": AGENT_TURNS, "tools": [READ, BASH]},
    "agent loop, no thinking": {"messages": AGENT_TURNS, "tools": [READ, BASH], "thinking": 0},
    "agent loop, last turn a tool result": {"messages": AGENT_TURNS[:5], "tools": [READ, BASH]},
    "effort low": {"messages": AGENT_TURNS, "tools": [READ], "reasoning_effort": "low"},
    "effort xhigh": {"messages": AGENT_TURNS[:2], "reasoning_effort": "xhigh"},
    "effort high with tools": {"messages": AGENT_TURNS[:2], "tools": [READ], "reasoning_effort": "high"},
    "effort medium counts as high": {"messages": AGENT_TURNS[:2], "tools": [READ], "reasoning_effort": "medium", "jinja_effort": "high"},
    "a later system message": {"messages": AGENT_TURNS[:2] + [{"role": "system", "content": "Mail arrived."}], "tools": [READ]},
}


def jinja_render(case: dict) -> str:
    """What transformers' apply_chat_template prints (vLLM parses tool-call arguments into dicts first)."""
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)

    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    with open(os.path.join(ROOT, "tests", "data", "qwen4_chat_template.jinja")) as f:
        # {% generation %} marks the span a trainer masks; it prints nothing and plain jinja2 does not know the tag
        tpl = env.from_string(re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", f.read()))
    messages = json.loads(json.dumps(case["messages"]))
    for m in messages:
        for tc in m.get("tool_calls", []):
            tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
    kw = {"enable_thinking": bool(case.get("thinking", 1))}
    if "reasoning_effort" in case:
        kw["reasoning_effort"] = case.get("jinja_effort", case["reasoning_effort"])
    return tpl.render(messages=messages, tools=case.get("tools"), add_generation_prompt=True, **kw)


class Qwen4ChatTemplate(unittest.TestCase):
    def test_matches_official_template(self):
        names = list(CASES)
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
            for n in names:
                f.write(json.dumps({"arch": "qwen4", **CASES[n]}) + "\n")
        try:
            out = subprocess.run([os.path.join(BUILD, "veltra-gen"), "--render-chat", f.name],
                                 capture_output=True, text=True, check=True).stdout.splitlines()
        finally:
            os.unlink(f.name)
        self.assertEqual(len(out), len(names))
        for n, line in zip(names, out):
            with self.subTest(case=n):
                self.assertEqual(json.loads(line), jinja_render(CASES[n]))


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
