"""Refuse a chat template that is not a template.

A Hugging Face download that does not fetch LFS content leaves a stub file: `chat_template.jinja` containing the
literal text "Entry not found". The converter read it, embedded it as the model's chat template, and the resulting
.vlt silently erased tool-call tags — our assistant could not call tools for a day and the symptom looked like a
hang. The converter was not buggy: it trusted its input. This guard makes that input impossible to ship.
"""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
try:
    from export_qwen4_stream import read_chat_meta  # noqa: E402
except ModuleNotFoundError:
    read_chat_meta = None   # the converter needs torch; the guard does not, and that is the point
from chat_template_guard import validate_chat_template  # noqa: E402


def _meta(dirpath, jinja_text, config):
    if jinja_text is not None:
        with open(os.path.join(dirpath, "chat_template.jinja"), "w", encoding="utf-8") as f:
            f.write(jinja_text)
    with open(os.path.join(dirpath, "tokenizer_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f)
    with open(os.path.join(dirpath, "tokenizer.json"), "w", encoding="utf-8") as f:
        json.dump({"added_tokens": []}, f)


class TestChatTemplateGuard(unittest.TestCase):
    def test_a_stub_jinja_is_refused(self):
        with self.assertRaises(ValueError):
            validate_chat_template("Entry not found", "chat_template.jinja")

    def test_an_empty_template_is_refused(self):
        for bad in ("", "   ", None):
            with self.assertRaises(ValueError):
                validate_chat_template(bad, "tokenizer_config.json")

    def test_a_short_template_is_refused(self):
        with self.assertRaises(ValueError):
            validate_chat_template("{% if x %}", "chat_template.jinja")

    def test_an_lfs_pointer_is_refused(self):
        with self.assertRaises(ValueError):
            validate_chat_template("version https://git-lfs.github.com/spec/v1", "chat_template.jinja")

    @unittest.skipIf(read_chat_meta is None, "the converter needs torch")
    def test_a_real_template_passes_through_read_chat_meta(self):
        real = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}" * 8
        with tempfile.TemporaryDirectory() as d:
            _meta(d, real, {"chat_template": real})
            _, _, chat, _ = read_chat_meta(d, {})
            self.assertIn("messages", chat)

    @unittest.skipIf(read_chat_meta is None, "the converter needs torch")
    def test_read_chat_meta_refuses_the_stub(self):
        with tempfile.TemporaryDirectory() as d:
            _meta(d, "Entry not found", {"chat_template": "real"})
            with self.assertRaises(ValueError):
                read_chat_meta(d, {})

    def test_the_guard_names_the_file_it_rejects(self):
        with self.assertRaises(ValueError) as cm:
            validate_chat_template("Entry not found", "chat_template.jinja")
        self.assertIn("chat_template.jinja", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
