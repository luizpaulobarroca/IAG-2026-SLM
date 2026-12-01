# Ch. 4–5 · Running Inference and Exploring ONNX

**Presenter:** Luiz Paulo Barroca  
**Source material:** [Runnable notebook (`caps4e5_exemplos.ipynb`)](https://github.com/luizpaulobarroca/IAG-2026-SLM/blob/docs/slm-profiling-wiki-20261125/chapters/04-05-inference-and-onnx/caps4e5_exemplos.ipynb)  
**Book reference:** Guglielmo Iozzia, *Domain-Specific Small Language Models* (Manning, 2026), Chapters 4 and 5.

---

## Overview

Before optimizing a model, you need to measure **how much memory it requires**, **how long generation takes**, and **where the hardware bottleneck sits**. Chapter 4 builds that diagnostic toolkit; Chapter 5 introduces **ONNX** and **ONNX Runtime** as a portable graph representation and execution engine that prepares the ground for quantization (Chapter 6) and CPU profiling (Chapter 10).

---

## Chapter 4 · Running Inference

**Reference model:** `EleutherAI/gpt-neo-2.7B` (~2.65B parameters).  
**Reference hardware:** NVIDIA T4 GPU (16 GB VRAM, 300 GB/s memory bandwidth, 65 TFLOPS FP16 Tensor Core peak).

### 1. Memory Estimation Formula

Each parameter occupies 4 bytes in FP32, 2 bytes in FP16, 1 byte in INT8, or 0.5 bytes in INT4. The book's rule of thumb for inference memory adds a 20% headroom factor for the KV cache and runtime overhead:

```text
memory_GB = (4 * P) / (32 / F) * 1.2
```

where `P` is the parameter count in billions and `F` is the bit width (32, 16, or 8).

| Model | Precision | Estimated Inference Memory |
|---|---|---:|
| GPT-Neo 2.7B | FP32 (32-bit) | 12.96 GB |
| GPT-Neo 2.7B | FP16 (16-bit) | 6.48 GB |
| GPT-Neo 2.7B | INT8 (8-bit) | 3.24 GB |
| Mistral 7B | FP32 (32-bit) | 33.60 GB |
| Mistral 7B | FP16 (16-bit) | 16.80 GB |

The notebook also cross-checks this with Hugging Face `accelerate estimate-memory`, noting why `accelerate` reports 9.89 GiB for FP32 weights alone (~2.65B actual parameters divided by `1024^3` bytes per GiB, without the 1.2x overhead factor).

### 2. Inference Modes and Key Metrics

The notebook demonstrates text completion, batched generation, few-shot learning, and code generation with `GPTNeoForCausalLM` and `device_map="auto"`, and defines the four core serving metrics:

- **TTFT (Time to First Token):** latency of the parallel **prefill** phase over the prompt.
- **TPOT (Time per Output Token):** latency of each sequential autoregressive **decode** step.
- **Total latency:** `TTFT + TPOT * (generated_tokens - 1)`.
- **Throughput:** total tokens generated per second across concurrent sequences.

### 3. KV Cache

Autoregressive generation splits into **prefill** (all prompt tokens processed in parallel to populate K and V caches) and **decode** (one new token per step). Because past K and V vectors do not change, caching them avoids recomputing the entire sequence on every token (~5x speedup in the notebook's comparison), at the cost of memory growing linearly with sequence length:

```text
kv_cache_bytes_per_token = 2 * bytes_per_element * n_layers * d_model
```

### 4. Memory-Bound vs. Compute-Bound Diagnostics

A GPU's compute-to-bandwidth ratio on an NVIDIA T4 in FP16 is:

```text
ops_per_byte = 65e12 FLOPS / 300e9 bytes/s ≈ 216.7 ops/byte
```

Comparing this hardware ceiling against the model's **arithmetic intensity** (`total_ops / total_bytes_moved`):

- **Attention over full context:** ~30 ops/byte (below 216.7 -> **memory-bound**).
- **Single-token autoregressive decode:** ~0.5 ops/byte (strongly **memory-bound**).

Because decode is memory-bound, single-token latency can be approximated directly from weight reads:

```text
time_per_token ≈ model_bytes / memory_bandwidth
               ≈ (2.7e9 * 4 bytes) / 300e9 bytes/s ≈ 36 ms
```

### 5. Batching and Optional Appendices

- **Batching** reuses each weight read across multiple sequences, increasing arithmetic intensity and throughput at the expense of per-request latency and KV-cache VRAM.
- **Appendix A (LM-Eval):** standardized benchmark evaluation harness (`lm-eval`).
- **Appendix B (DeepSpeed):** kernel substitution for inference latency reduction (-18% reported in the book).

### Book Caveats Verified in the Notebook

The notebook explicitly documents three numerical inconsistencies found while reproducing the book's examples:

1. **FP16 vs. FP32 memory for GPT-Neo:** the book cites 5.4 GB (missing the 1.2x overhead factor) and elsewhere writes 12.96 GB for half precision (12.96 GB is actually FP32; FP16 with 1.2x is **6.48 GB**).
2. **GPT-Neo 2.7B dimensions:** the book's KV-cache batching calculation uses 24 layers and hidden size 2048 (3 sequences), whereas GPT-Neo 2.7B actually has **32 layers and hidden size 2560** (~655 KB/token, fitting ~2 sequences of 2,048 tokens).
3. **T4 peak FLOPS:** 65 TFLOPS is the **FP16 Tensor Core** peak; FP32 peak is ~8.1 TFLOPS (~27 ops/byte). Full-context attention sits near the boundary in FP32, while single-token decode (~0.5 ops/byte) remains strongly memory-bound either way.

---

## Chapter 5 · Exploring ONNX and ONNX Runtime

**ONNX (Open Neural Network Exchange)** decouples the trained model from its training framework (PyTorch/TensorFlow) by representing it as a portable computation graph of typed operators. **ONNX Runtime (ORT)** executes that graph through hardware-specific **Execution Providers** (`CPUExecutionProvider`, `CUDAExecutionProvider`, TensorRT, CoreML, etc.).

```mermaid
flowchart LR
    PT["PyTorch Model"] --> EXP["Export to .onnx<br/>(graph + weights)"]
    EXP --> VAL["Validate<br/>check_model + np.allclose"]
    VAL --> OPT["Graph Optimization<br/>ORT_ENABLE_BASIC / EXTENDED / ALL"]
    OPT --> RUN["ONNX Runtime<br/>CPU / CUDA + IOBinding"]
```

### Key Topics Covered in the Notebook

1. **ONNX types and manual graph construction (5.2):** building a linear regression graph directly with the `onnx.helper` API (`make_node`, `make_graph`, `make_model`).
2. **ONNX Runtime sessions and Execution Providers (5.3–5.4):** inspecting available providers and running inference via `ort.InferenceSession`.
3. **BERT on CPU and GPU (5.5–5.6):** exporting `bert-base-uncased` to ONNX, validating structural integrity (`onnx.checker.check_model`) and numerical equivalence (`np.allclose` against PyTorch), benchmarking PyTorch vs. ORT on CPU (book reports -18% latency from conversion alone and -22% with graph optimization), and switching to `CUDAExecutionProvider`.
4. **GPT-2 on GPU (5.6.1):** exporting a decoder-only model (`gpt2`), with practical adaptations for modern `transformers` (exporting `attention_mask` alongside `input_ids`, setting `use_cache=False`, wrapping the model to return logits only, and saving to `gpt2.onnx`).
5. **IOBinding (5.6.2):** eliminating redundant CPU <-> GPU memory copies by binding pre-allocated device buffers directly to the ORT session (`session.io_binding()`, `bind_input`, `bind_output`, `run_with_iobinding`).
