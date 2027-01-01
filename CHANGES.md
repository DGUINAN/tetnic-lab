# What we changed

## qwen4_fast

Nothing. `engines/qwen4_fast` is the authors' version `d0e0fcf` of 2026-12-14.

## Veltra

Based on the authors' version `1886f75` of 2026-12-21. Our changes:

- **Server:** tool calls for Qwen4 in the OpenAI format; the chat template that comes with the model file is used, and a broken template is refused; settings for default temperature, top-p and the longest answer; the EAGLE-3 helper model can be used in the server.
- **Long conversations:** the limit on context length went from 32,768 to 1,048,576 tokens; the EAGLE-3 helper keeps working beyond 40,000 tokens.
- **Guide for converting Qwen4:** the download commands work with the current `hf` tool, and the tokenizer files are copied to where the converter looks for them. We ran the whole conversion once with the `UD-Q4_K_XL` files, on Linux.
- **Computers with two processors:** with `VELTRA_NUMA_SPLIT=1`, each half of the processor reads its half of the model from its own memory. Experimental.
- **Towards tetnic-vllm:** paged conversation memory, a step-by-step interface (`vt_*`) and a vLLM plugin (`python/vllm_veltra`) with prefix caching. Experimental.

## The small engine (`engines/small`)

Our own. It uses ggml from a fork of llama.cpp (`957aeb2`, MIT), with changes of ours mostly for Metal, and without the folders of backends we don't use. Details: `engines/small/dory/ggml/VENDORED.md`.
