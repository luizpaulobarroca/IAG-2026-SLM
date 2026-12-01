# IAG-2026-SLM · Small Language Models (PPGI058 / UFAL)

Repositório da equipe de **Small Language Models (SLMs)** na disciplina *Inteligência Artificial Generativa* (PPGI058 · IC / UFAL · 2026.2), baseado no livro *Domain-Specific Small Language Models: Efficient AI for Local Deployment* (Guglielmo Iozzia, Manning, 2026).

Este repositório reúne:
1. **Os materiais originais da equipe organizados por capítulo** em [`chapters/`](chapters/) (slides, notebooks executáveis e demos de deploy).
2. **A documentação consolidada e ordenada por capítulo para a wiki da disciplina** em [`content/small-language-model/`](content/small-language-model/) e [`integration/`](integration/), pronta para integração via Pull Request em [`victorflll/PPGI058-INTELIGENCIA-ARTIFICIAL-GENERATIVA`](https://github.com/victorflll/PPGI058-INTELIGENCIA-ARTIFICIAL-GENERATIVA).

---

## Conteúdo Ordenado por Capítulo

| Capítulos | Tema | Apresentador | Pasta no Repositório | Página da Wiki (EN) |
|---|---|---|---|---|
| **Cap. 1–2** | Small Language Models, especialização de domínio e LoRA no BERTimbau | Geraldo de Oliveira Santos Neves Neto | [`chapters/01-02-slm-and-domain-specialization/`](chapters/01-02-slm-and-domain-specialization/) | [`01-02-slm-domain-specialization.md`](content/small-language-model/chapters/01-02-slm-domain-specialization.md) |
| **Cap. 4–5** | Inferência, KV cache, memory-bound × compute-bound, ONNX e ONNX Runtime | Luiz Paulo Barroca | [`chapters/04-05-inference-and-onnx/`](chapters/04-05-inference-and-onnx/) | [`04-05-inference-and-onnx.md`](content/small-language-model/chapters/04-05-inference-and-onnx.md) |
| **Cap. 6 e 9** | Benchmark de quantização (FP16, INT8, NF4, GPTQ, GGUF) e FlexGen / SmoothQuant / BitNet | Gustavo Domingos de Oliveira | [`chapters/06-09-quantization-and-advanced/`](chapters/06-09-quantization-and-advanced/) | [`06-09-quantization-and-advanced.md`](content/small-language-model/chapters/06-09-quantization-and-advanced.md) |
| **Cap. 7 e 10** | Profiling de SLMs em CPU com ONNX Runtime, Lei de Amdahl, otimização de grafo e INT8/FP16 | Dante de Araújo Costa | [`chapters/07-10-profiling-and-optimization/`](chapters/07-10-profiling-and-optimization/) | [`practice/profiling/overview.md`](content/small-language-model/practice/profiling/overview.md) (7 páginas) |
| **Cap. 11–12** | Deploy em produção (FastAPI + ONNX), laptop (GGUF + Ollama) e Android (MLC LLM / TVM) | Fernando Souza | [`chapters/11-12-deployment-and-edge/`](chapters/11-12-deployment-and-edge/) | [`11-12-deployment-and-edge.md`](content/small-language-model/chapters/11-12-deployment-and-edge.md) |
| **Cap. 13** | Implementação de RAG local com PyMuPDF, `multilingual-e5-base`, LanceDB e Llama 3.2 3B | Jordan Santos | [`chapters/13-rag/`](chapters/13-rag/) | [`13-rag.md`](content/small-language-model/chapters/13-rag.md) |

> Os Capítulos 3 e 8 do livro não tiveram apresentações dedicadas nesta edição do seminário.

---

## Estrutura do Repositório

```text
IAG-2026-SLM/
├── README.md
├── chapters/
│   ├── 01-02-slm-and-domain-specialization/
│   │   ├── Small Language Models — Capítulos 1 e 2.pdf
│   │   └── notebook-geraldo-cap1e2.ipynb
│   ├── 04-05-inference-and-onnx/
│   │   └── caps4e5_exemplos.ipynb
│   ├── 06-09-quantization-and-advanced/
│   │   └── cap6e9_quantizacao_benchmark.ipynb
│   ├── 07-10-profiling-and-optimization/
│   │   └── slm-python-profiling.ipynb
│   ├── 11-12-deployment-and-edge/
│   │   ├── apresentacao_slms_deploy.ipynb
│   │   ├── guia.md
│   │   ├── assets/
│   │   ├── demo1_cloud_onnx/
│   │   ├── demo2_local_gguf/
│   │   └── demo3_android_mlc/
│   └── 13-rag/
│       └── cap13_implementacao_rag.ipynb
├── content/
│   └── small-language-model/          # Conteúdo pronto para a wiki (GitHub Pages)
│       ├── overview.md
│       ├── chapters/
│       ├── practice/profiling/
│       └── team/team.md
└── integration/
    ├── README.md                      # Guia passo a passo para abrir o PR na wiki upstream
    └── small-language-model.json      # Fragmento do nó SLM para content/structure.json
```

## Próximo Passo: Integração com a Wiki da Disciplina

Siga as instruções em [`integration/README.md`](integration/README.md) para validar o preview local via HTTP e abrir o Pull Request em `victorflll/PPGI058-INTELIGENCIA-ARTIFICIAL-GENERATIVA`.
