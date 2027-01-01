"""Refuse a chat template that is not a template.

A Hugging Face download that skips LFS content leaves a stub file: `chat_template.jinja` whose whole body is
"Entry not found". The converter read it, embedded it as the model's chat template, and the resulting .vlt silently
erased tool-call tags — our assistant could not call tools for a day and the symptom looked like a hang. The converter
was not buggy: it trusted its input. This guard makes that input impossible to ship.

Kept in its own module with no heavy imports so it is testable anywhere, without torch.
"""

STUB_MARKERS = ("Entry not found", "Not Found", "LFS pointer", "version https://git-lfs")
MIN_TEMPLATE_CHARS = 64


def validate_chat_template(chat, source):
    """Raise ValueError when `chat` cannot be a real chat template read from `source`."""
    if chat is None or not str(chat).strip():
        raise ValueError(f"no chat template found in {source}: refusing to build a model that cannot render chat")
    text = str(chat).strip()
    if len(text) < MIN_TEMPLATE_CHARS:
        raise ValueError(f"chat template from {source} is {len(text)} chars, too short to be a template "
                         f"(a stub from an incomplete download?): refusing to convert")
    for marker in STUB_MARKERS:
        if marker in text[:256]:
            raise ValueError(f"chat template from {source} looks like a download stub ({marker!r}): refusing to convert")
    return text
