# Ch. 11–12 · Deployment and Serving: Cloud, Laptop, and Android Edge

**Presenter:** Fernando Souza  
**Source material:** [Deployment folder (`chapters/11-12-deployment-and-edge/`)](https://github.com/luizpaulobarroca/IAG-2026-SLM/tree/docs/slm-profiling-wiki-20261125/chapters/11-12-deployment-and-edge) · [Presentation notebook (`apresentacao_slms_deploy.ipynb`)](https://github.com/luizpaulobarroca/IAG-2026-SLM/blob/docs/slm-profiling-wiki-20261125/chapters/11-12-deployment-and-edge/apresentacao_slms_deploy.ipynb) · [Technical guide (`guia.md`, Portuguese)](https://github.com/luizpaulobarroca/IAG-2026-SLM/blob/docs/slm-profiling-wiki-20261125/chapters/11-12-deployment-and-edge/guia.md)  
**Book reference:** Guglielmo Iozzia, *Domain-Specific Small Language Models* (Manning, 2026), Chapters 11 (*Deployment and serving*) and 12 (*Running on your laptop*).

---

## Overview

Chapters 11 and 12 take a single small language model — **`Qwen2.5-0.5B-Instruct`** (~490M parameters) — and deploy it across **three progressively tighter hardware environments**, from a containerized cloud microservice down to a local laptop and an offline Android smartphone:

![General SLM deployment pipeline across cloud, laptop, and Android](figures/fluxo_geral_slms.svg)

| Demo | Target Environment | Format & Precision | Approx. Weight Size | Runtime Stack |
|---|---|---|---:|---|
| **Demo 1** | Cloud / Production server | ONNX (`FP32`) | ~1,890 MB | ONNX Runtime (`CPUExecutionProvider`) + FastAPI + Docker |
| **Demo 2** | Local laptop / Desktop | GGUF (`Q8_0`) | ~506 MB | `llama.cpp` converter + Ollama + Open WebUI (Docker) |
| **Demo 3** | Mobile / Android edge | MLC (`q4f16_1`) | ~265 MB | MLC LLM + Apache TVM (OpenCL) + Native Android APK |

*(For reference, the original Hugging Face `safetensors` checkpoint in `BF16` is ~942 MB.)*

---

## Architectural Foundations

### 1. Precision Formats Across Targets

- **`FP32` (~1,890 MB, 4 bytes/param):** native CPU SIMD support (AVX2 / AVX-512) with full IEEE 754 precision for server CPU inference.
- **`BF16` (~942 MB, 2 bytes/param):** retains FP32's 8-bit exponent range while truncating the mantissa to 7 bits — used by the original Hugging Face weights.
- **`Q8_0` (~506 MB, 1 byte/param + scale):** symmetric 8-bit integer quantization in contiguous blocks of 32 weights sharing one FP16 scale factor (`delta`), cutting size by ~73% vs. FP32 with minimal perplexity impact.
- **`q4f16_1` (~265 MB, 0.5 byte/param):** 4-bit grouped integer weights packed 8 per `uint32` with FP16 scales and activations — reducing mobile LPDDR memory traffic by ~7x vs. FP32.

### 2. Grouped-Query Attention (GQA)

`Qwen2.5-0.5B-Instruct` uses **14 Query heads** sharing **2 Key heads and 2 Value heads**, shrinking the **KV cache by 7x** (`14 / 2 = 7`) compared to standard Multi-Head Attention. That reduction is what keeps multi-turn context practical on modest server CPUs and mobile RAM.

---

## Demo 1 · Cloud Microservice (ONNX Runtime + FastAPI + Docker)

![Demo 1 architecture: ONNX Runtime + FastAPI + Docker](figures/fluxo_demo1_onnx.svg)

1. **Decoupled inference pipeline:** Hugging Face's Rust `tokenizers` library handles ChatML formatting and Byte-Level BPE tokenization; the compiled C++ ONNX graph (`model.onnx`) executes pure tensor math (`input_ids` -> `logits`); the detokenizer maps token IDs back to text. Because PyTorch is not needed at serving time, the production Docker image drops 2–4 GB of framework overhead.
2. **Stateless KV-cache loop:** the exported ONNX graph exposes explicit `past_key_values.X.key/value` inputs and `present.X.key/value` outputs across all 24 layers (48 tensors). Prefill passes empty KV tensors (`shape=[1, 2, 0, 64]`); each decode step feeds 1 token (`shape=[1, 1]`) and pipes `present_kv` back as `past_kv`.
3. **Graph optimization:** `GraphOptimizationLevel.ORT_ENABLE_ALL` fuses adjacent operations (such as `MatMul + Add + SiLU`) to keep intermediate values in CPU registers instead of round-tripping to RAM.
4. **Serving:** FastAPI exposes `POST /generate` and Swagger UI inside a containerized service (`demo1_cloud_onnx/Dockerfile`, `docker-compose.yml`).

---

## Demo 2 · Local Laptop (GGUF + `llama.cpp` + Ollama + Open WebUI)

![Demo 2 architecture: GGUF + Ollama + Open WebUI](figures/fluxo_demo2_gguf.svg)

1. **Conversion & quantization:** converts Hugging Face `safetensors` weights into a single `.gguf` file quantized to `Q8_0` using `llama.cpp`.
2. **Zero-copy loading (`mmap`):** `.gguf` aligns tensors to memory pages so `llama.cpp` maps the file directly from SSD into virtual memory via `mmap()`, enabling near-instant startup without duplicating buffers.
3. **SIMD acceleration:** executes quantized dot products directly on CPU vector units (x86 AVX2 / ARM NEON).
4. **Isolated Docker stack:** `demo2_local_gguf/docker-compose.yml` launches `slm-ollama` (backend on host port `11435`, importing `Modelfile`) and `slm-open-webui` (browser chat UI on `http://localhost:3000`).

---

## Demo 3 · Native Android Device (MLC LLM + Apache TVM + APK)

![Demo 3 architecture: MLC LLM + Apache TVM + Android APK](figures/fluxo_demo3_android_mlc.svg)

1. **Quantization (`q4f16_1`):** compresses `Qwen2.5-0.5B-Instruct` to ~265 MB with `mlc-chat-config.json`.
2. **Native graph compilation:** Apache TVM compiles the model graph ahead-of-time for `aarch64-linux-android` targeting the mobile GPU via OpenCL.
3. **Offline APK provisioning:** packages the TVM runtime (`mlc4j`) and chat app (`MLCChat`) into a standalone Android APK capable of fully offline on-device inference.

---

## How to Run Locally

Prerequisites: [`uv`](https://docs.astral.sh/uv/) and Docker (plus Android SDK / USB debugging for Demo 3). Run from `chapters/11-12-deployment-and-edge/` so all relative paths resolve correctly:

```bash
cd chapters/11-12-deployment-and-edge
uv sync
uv run jupyter lab apresentacao_slms_deploy.ipynb
```
