"""Use the pinned checkpoint renderer with QEngine's local fast tokenizer."""
import hashlib
from pathlib import Path
import sys
from types import ModuleType

from tokenizers import Tokenizer


RENDERER_SHA256 = "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7"


class Qwen4Template:
    def __init__(self, model_dir, tokenizer, tokenizer_json):
        source = Path(model_dir) / "encoding_qwen4.py"
        # Load the reviewed renderer version used by this checkpoint.
        body = source.read_bytes()
        if hashlib.sha256(body).hexdigest() != RENDERER_SHA256:
            raise ValueError(f"unrecognized Qwen4 chat renderer in {source}")
        module = ModuleType("_qengine_qwen4_renderer")
        module.__file__ = str(source)
        sys.modules[module.__name__] = module
        exec(compile(body, str(source), "exec"), module.__dict__)
        self.special = tokenizer
        self.literal = Tokenizer.from_str(tokenizer_json)
        self.literal.encode_special_tokens = True
        self.encoder = module.Qwen4ChatEncoder(self)

    def tokenize_segment(self, text, *, allow_special=False):
        tokenizer = self.special if allow_special else self.literal
        return tokenizer.encode(text, add_special_tokens=False).ids

    def segments(self, messages, tools=None, *, enable_thinking=None, reasoning_effort=None, **kw):
        effort = {"medium": "low", "minimal": "low", "max": "xhigh"}.get(reasoning_effort, reasoning_effort)
        if enable_thinking is False:
            effort = "off"
        return self.encoder.encode(
            messages, tools, add_generation_prompt=True, enable_thinking=enable_thinking,
            reasoning_effort=effort, preserve_thinking=kw.get("preserve_thinking", True),
        )

    def render(self, messages, tools=None, **kw):
        return "".join(segment.text for segment in self.segments(messages, tools, **kw))
