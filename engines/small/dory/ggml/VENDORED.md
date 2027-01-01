# Vendored ggml

A copy of the `ggml/` tree from:

- Source: https://github.com/shan18/llama.cpp (a fork of ggml-org/llama.cpp)
- Branch: `nemotron-academia`
- Commit: `957aeb2e512bf105175ef5992d61d4e1842c9755`
- Licence: MIT (file `LICENSE` in this directory, ggml authors, 2023-2026).

It is a copy and not a submodule, so that this engine keeps building even if the
fork disappears. The fork adds `GGML_OP_GATED_DELTA_NET`, which Dory needs.

In this repository the folders of the backends we don't use were removed from
`src/` (everything except `ggml-cpu` and `ggml-metal`). Some files
in the remaining folders carry changes of ours, mostly for Metal. Don't update
this copy without running the comparison tests again.
