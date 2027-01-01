"""Write a vLLM model directory for a Veltra .vlt: config.json (HF fields vLLM sizes with + "veltra_model") and, optionally, the
tokenizer files copied from an HF directory.

  python -m vllm_veltra.mkmodel MODEL.vlt OUT_DIR [--tokenizer HF_DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

from ._lib import VtEngine

_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt",
                    "generation_config.json", "chat_template.jinja")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("vlt")
    ap.add_argument("out")
    ap.add_argument("--tokenizer", default=None)
    a = ap.parse_args()
    e = VtEngine(os.path.abspath(a.vlt), 1, 256)
    i = e.info
    os.makedirs(a.out, exist_ok=True)
    heads = max(1, int(i["hidden"]) // int(i["head_dim"]))
    cfg = {
        "architectures": ["VeltraForCausalLM"],
        "model_type": "qwen3",   # a type transformers knows; vLLM picks the class by "architectures"
        "veltra_model": os.path.abspath(a.vlt),
        "vocab_size": int(i["vocab"]),
        "hidden_size": int(i["hidden"]),
        "num_hidden_layers": int(i["layers"]),
        "num_attention_heads": heads,
        "num_key_value_heads": int(i["kv_heads"]),
        "head_dim": int(i["head_dim"]),
        "intermediate_size": int(i["hidden"]) * 4,
        "max_position_embeddings": int(e.meta.get("max_position_embeddings") or 32768),
        "torch_dtype": "float32",
        "tie_word_embeddings": False,
    }
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    if a.tokenizer:
        for n in _TOKENIZER_FILES:
            p = os.path.join(a.tokenizer, n)
            if os.path.exists(p):
                shutil.copy(p, os.path.join(a.out, n))
    e.close()
    print(os.path.join(a.out, "config.json"))


if __name__ == "__main__":
    main()
