# Ch. 6 & 9 · Quantization Benchmark and Advanced Techniques

**Presenter:** Gustavo Domingos de Oliveira  
**Source material:** [Runnable notebook (`cap6e9_quantizacao_benchmark.ipynb`)](https://github.com/luizpaulobarroca/IAG-2026-SLM/blob/docs/slm-profiling-wiki-20261125/chapters/06-09-quantization-and-advanced/cap6e9_quantizacao_benchmark.ipynb)  
**Book reference:** Guglielmo Iozzia, *Domain-Specific Small Language Models* (Manning, 2026), Chapters 6 and 9.

---

## Overview

Chapter 4 showed that LLM inference is heavily constrained by memory footprint and memory bandwidth. **Chapter 6** systematically benchmarks quantization across floating-point, 8-bit integer, and 4-bit formats on both GPU and CPU using **`Qwen2.5-1.5B`** under a controlled measurement protocol (WikiText perplexity with 95% bootstrap confidence intervals, top-1 token agreement, HellaSwag accuracy, weight memory, peak VRAM, forward throughput, and generation speed). **Chapter 9** extends the discussion to three advanced techniques that address the limits observed in the benchmark: **FlexGen**, **SmoothQuant**, and **BitNet**.

---

## Chapter 6 · Comparative Quantization Benchmark (`Qwen2.5-1.5B`)

**Hardware:** NVIDIA T4 GPU (`transformers` + `bitsandbytes` / GPTQ) for Parts 1–3 and Colab CPU (`llama.cpp` GGUF) for Part 4.

### Part 1 · Floating Point: FP32, FP16, and BF16

- **Memory:** FP16 cuts weight memory exactly in half compared to FP32 (**2.88 GiB vs. 5.75 GiB**).
- **Quality:** virtually identical — FP16 perplexity delta is **-0.01%** (95% CI `[-0.02%, 0.00%]`), top-1 agreement **99.7%**, and identical HellaSwag (**67.6%**).
- **Speed:** forward pass accelerates **3.7x** (4,584 vs. 1,233 tok/s via Tensor Cores), whereas single-sequence generation (batch 1) shows overlapping ranges (**28.7 tok/s** FP32 vs. **25.7 tok/s** FP16) because fixed per-step Python/framework overhead hides the smaller weight reads.
- **BF16 note:** measured separately on a GPU with native BF16 support, showing **+0.09%** perplexity and **97.5%** top-1 agreement without overflow risk.

### Part 2 · 8-Bit Integers: `LLM.int8()` (`bitsandbytes`)

Because Transformer activations contain systematic **outliers**, naive per-tensor INT8 quantization degrades accuracy. Block-wise quantization and `LLM.int8()` isolate outlier channels in FP16 while multiplying the remaining weights in INT8.

- **Quality:** **+0.74%** perplexity (95% CI `[+0.52%, +0.96%]`), top-1 agreement **95.7%**, HellaSwag **67.8%** (+0.2 pp, CI `[-1.0, +1.6]`, no detectable task loss).
- **Memory:** **1.66 GiB** (1.7x smaller than FP16 rather than 2x, averaging ~9.2 bits/weight because the embedding matrix remains in 16-bit).
- **Speed:** generation is **4.2x slower** than FP16 at batch 1 (**6.0 vs. 25.7 tok/s**), a ratio that persists at batches 8 and 32 due to mixed-precision decomposition overhead; forward throughput drops only 9% (4,158 vs. 4,584 tok/s).

### Part 3 · 4-Bit on GPU: NF4 and GPTQ

- **Memory:** **NF4 uses 1.05 GiB** and **GPTQ uses 1.07 GiB** (~2.7x smaller than FP16). Effective size is **~5.8–6.0 bits/weight** rather than 4 bits because the tied embedding/output matrix (~233M parameters for Qwen2.5's 152k vocabulary) stays in 16-bit (~0.43 GiB, ~40% of total weights).
- **Quality:** contrary to the initial hypothesis, **GPTQ lost more perplexity than NF4** (**+14.2% vs. +9.6%** over FP32; +4.2% difference in 100% of bootstrap resamples; top-1 agreement 82.8% vs. 84.3%). Possible causes noted in the notebook include group size (64 for NF4 vs. 128 for GPTQ), conservative checkpoint flags (`desc_act=False`, `sym=True`), and calibration-domain mismatch. On HellaSwag, neither showed detectable degradation (NF4 -0.8 pp, GPTQ -0.6 pp, both CIs include zero).
- **Speed:** both generated **~18 tok/s** at batch 1 (~0.7x FP16) under `transformers`; dequantization cost outweighed reduced memory reads, and quantization did not outpace FP16 at any tested batch size in `transformers`.

### Part 4 · 4-Bit and 8-Bit on CPU: GGUF (`llama.cpp`)

Evaluated on 4 WikiText windows (~2,000 tokens) on CPU:

| Format | Perplexity Delta (4 windows vs. FP16) | CPU Generation Speed | Takeaway |
|---|---:|---:|---|
| **Q8_0** | +1.7% | 4.8 tok/s | Close to GPU INT8 fidelity |
| **Q5_K_M** | +2.2% | 5.3 tok/s | Strong sweet spot: 15% more RAM than Q4_K_M, ~4x lower perplexity loss |
| **Q4_K_M** | +9.6% | **7.3 tok/s** | 1.5x faster than Q8_0 on CPU (RAM bandwidth is the true bottleneck) |
| **Q2_K** | +78.0% | 6.8 tok/s | Severe quality collapse and slower than Q4_K_M due to bit-unpacking overhead |

### Part 5 · Practical Decision Matrix

| Scenario | Recommended Technique | Key Measured Trade-off (`Qwen2.5-1.5B`) |
|---|---|---|
| Ampere+ GPU, fits in 16-bit | **BF16** | 2x smaller than FP32, no calibration, no overflow risk |
| Older GPU (T4/V100), fits in 16-bit | **FP16** | No measurable quality loss; fastest across all tested batches in `transformers` |
| Does not fit in 16-bit, quality priority | **INT8 (`LLM.int8()`)** | 1.7x smaller than FP16, +0.74% ppl, ~4x slower generation |
| Tight VRAM, experimentation / QLoRA | **NF4** | 2.75x smaller than FP16, instant quantization without calibration |
| Serving 4-bit on GPU with dedicated engine | **GPTQ** (or AWQ) | Pre-quantized checkpoints; speed gains depend on specialized serving engines (vLLM, TGI) |
| CPU, laptop, edge, or GPU-less server | **GGUF (`Q4_K_M` or `Q5_K_M`)** | Single file, no PyTorch; fewer bits directly accelerate CPU RAM-bound decoding |

> **Peak VRAM caveat:** during batched forward passes (4 x 512 x 152k vocab logits), activations and logits dominate memory, shrinking the peak VRAM advantage of NF4 over FP16 from 2.75x (weights alone) to **1.5x** (3.4 vs. 5.2 GiB).

---

## Chapter 9 · Going Further: Advanced Optimization Techniques

The final section of the notebook presents conceptual overviews and illustrative code (not benchmarked in the same run) for three techniques that directly target the bottlenecks uncovered in Chapter 6:

- **FlexGen:** addresses **memory capacity limits** when even quantized weights do not fit in GPU VRAM. It offloads weights, KV cache, and activations across GPU, CPU RAM, and disk with 4-bit compression, trading single-request latency for high batched throughput.
- **SmoothQuant:** addresses **activation outliers** (Part 2) by mathematically migrating quantization difficulty from activations into weights, enabling full INT8 matrix multiplication without falling back to FP16 like `LLM.int8()`.
- **BitNet:** pushes weight compression to **1-bit (or ternary 1.58-bit) weights**, replacing most floating-point multiplications with additions — at the cost of requiring models to be trained natively in that format.
