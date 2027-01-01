"""vllm-veltra: the Veltra CPU engine inside tetnic-vllm.

vLLM owns the block ids (seats, scheduling, paged KV allocation, prefix-cache hashing, eviction); Veltra owns the bytes and the math.
The model registers ONE virtual attention layer whose vLLM page is exactly one Veltra KV block (all KV layers, K and V, int8), and its
forward is one vt_step call over the whole scheduler step (engine/vt_api.h).
"""


def register() -> None:
    from vllm import ModelRegistry  # noqa: PLC0415

    if "VeltraForCausalLM" not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model("VeltraForCausalLM", "vllm_veltra.model:VeltraForCausalLM")
