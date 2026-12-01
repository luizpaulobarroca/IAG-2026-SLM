# Small Language Models · Overview

This section organizes the **Small Language Models (SLMs)** group's presentations, experiments, and runnable notebooks for the *Generative Artificial Intelligence* course (PPGI058 · IC / UFAL · 2026.2). The material follows Guglielmo Iozzia's *Domain-Specific Small Language Models: Efficient AI for Local Deployment* (Manning, 2026), ordered by chapter from conceptual foundations and domain specialization to inference mechanics, ONNX, quantization, CPU profiling, multi-target deployment, and local RAG.

## Chapter Roadmap

| Chapters | Topic | Presenter | Wiki Page | Source Material |
|---|---|---|---|---|
| Ch. 1–2 | Small Language Models & domain specialization (LoRA on BERTimbau) | Geraldo de Oliveira Santos Neves Neto | [Ch. 1–2 · SLMs & Domain Specialization](chapters/01-02-slm-domain-specialization.md) | [Notebook](https://github.com/luizpaulobarroca/IAG-2026-SLM/blob/docs/slm-profiling-wiki-20261125/chapters/01-02-slm-and-domain-specialization/notebook-geraldo-cap1e2.ipynb) (slides on chapter page) |
| Ch. 4–5 | Running inference, KV cache, memory-bound diagnostics & ONNX Runtime | Luiz Paulo Barroca | [Ch. 4–5 · Running Inference & ONNX](chapters/04-05-inference-and-onnx.md) | [Notebook](https://github.com/luizpaulobarroca/IAG-2026-SLM/blob/docs/slm-profiling-wiki-20261125/chapters/04-05-inference-and-onnx/caps4e5_exemplos.ipynb) |
| Ch. 6 & 9 | Quantization benchmark (FP16, INT8, NF4, GPTQ, GGUF) & advanced techniques | Gustavo Domingos de Oliveira | [Ch. 6 & 9 · Quantization & Advanced Techniques](chapters/06-09-quantization-and-advanced.md) | [Notebook](https://github.com/luizpaulobarroca/IAG-2026-SLM/blob/docs/slm-profiling-wiki-20261125/chapters/06-09-quantization-and-advanced/cap6e9_quantizacao_benchmark.ipynb) |
| Ch. 7 & 10 | CPU profiling, Amdahl's Law, graph optimization & INT8/FP16 validation | Dante de Araújo Costa | [Ch. 7 & 10 · Profiling & CPU Optimization](practice/profiling/overview.md) | [Notebook](https://github.com/luizpaulobarroca/IAG-2026-SLM/blob/docs/slm-profiling-wiki-20261125/chapters/07-10-profiling-and-optimization/slm-python-profiling.ipynb) |
| Ch. 11–12 | Deployment & serving from cloud to laptop and Android edge | Fernando Souza | [Ch. 11–12 · Deployment & Edge Serving](chapters/11-12-deployment-and-edge.md) | [Folder & Notebook](https://github.com/luizpaulobarroca/IAG-2026-SLM/tree/docs/slm-profiling-wiki-20261125/chapters/11-12-deployment-and-edge) |
| Ch. 13 | Retrieval-Augmented Generation (RAG) with LanceDB and Llama 3.2 3B | Jordan Santos | [Ch. 13 · Retrieval-Augmented Generation](chapters/13-rag.md) | [Notebook](https://github.com/luizpaulobarroca/IAG-2026-SLM/blob/docs/slm-profiling-wiki-20261125/chapters/13-rag/cap13_implementacao_rag.ipynb) |

> **Book coverage note:** Chapters 3 and 8 of Iozzia (2026) were not assigned as separate presentations in this edition of the seminar. All other chapters form a continuous progression from understanding and adapting SLMs to optimizing, deploying, and grounding them with external knowledge.

## How the Chapters Connect

```mermaid
flowchart LR
    C12["Ch. 1-2<br/>SLMs & LoRA<br/>Domain Specialization"] --> C45["Ch. 4-5<br/>Inference, KV Cache<br/>& ONNX Runtime"]
    C45 --> C69["Ch. 6 & 9<br/>Quantization Benchmark<br/>& FlexGen/SmoothQuant/BitNet"]
    C69 --> C710["Ch. 7 & 10<br/>CPU Profiling &<br/>Amdahl Optimization Loop"]
    C710 --> C1112["Ch. 11-12<br/>Cloud, Laptop &<br/>Android Deployment"]
    C1112 --> C13["Ch. 13<br/>Local RAG with<br/>LanceDB & Llama 3.2"]
```

## Source Repository & Reference

- **Book:** Guglielmo Iozzia, *Domain-Specific Small Language Models: Efficient AI for Local Deployment*, Manning, 2026.
- **Team repository (all notebooks, slides, and deployment demos):** [luizpaulobarroca/IAG-2026-SLM](https://github.com/luizpaulobarroca/IAG-2026-SLM).
- **Group members:** see [Group team](team/team.md).
