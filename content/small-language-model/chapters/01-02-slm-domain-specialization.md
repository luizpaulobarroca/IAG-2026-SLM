# Ch. 1–2 · Small Language Models and Domain Specialization

**Presenter:** Geraldo de Oliveira Santos Neves Neto  
**Source material:** [Runnable notebook (`notebook-geraldo-cap1e2.ipynb`)](https://github.com/luizpaulobarroca/IAG-2026-SLM/blob/docs/slm-profiling-wiki-20261125/chapters/01-02-slm-and-domain-specialization/notebook-geraldo-cap1e2.ipynb)  
**Book reference:** Guglielmo Iozzia, *Domain-Specific Small Language Models* (Manning, 2026), Chapters 1 and 2.

## Presentation Slides

The presentation slides were delivered in Portuguese:

[Small Language Models — Chapters 1 and 2 (Slides PDF)](pdfs/slm-chapters-1-2.pdf)

---

## Chapter 1 · What Is a Small Language Model?

A **Small Language Model (SLM)** uses the same Transformer architecture as a Large Language Model (LLM), but at a much smaller parameter scale — typically from hundreds of millions up to roughly **10 billion parameters**, compared to **100 billion or more** for frontier LLMs. The difference is one of scale and efficiency rather than principle:

- **Local execution:** runs on consumer CPUs or GPUs, keeping sensitive data inside the organization.
- **Efficiency:** lower memory, latency, and energy footprint — practical for offline, edge, and near-real-time workloads.
- **Affordable specialization:** adapts to private domain data without full retraining, making it viable in regulated sectors.
- **Agentic fit:** as argued by Belcak et al. (NVIDIA, 2025), SLMs are often sufficient and far more economical for many subtasks inside agentic systems.

### Transformer Families

Unlike recurrent architectures (RNN, LSTM, GRU) that process tokens sequentially, the Transformer (Vaswani et al., 2017) uses **self-attention** over token embeddings to relate all sequence positions in parallel. Three architectural families emerge:

| Family | Context Direction | Best Suited For | Examples |
|---|---|---|---|
| **Encoder–Decoder** | Bidirectional encoder + autoregressive decoder | Sequence-to-sequence tasks (summarization, translation) | T5, FLAN-T5 |
| **Encoder-only** | Bidirectional | Understanding, classification, prediction | BERT, DistilBERT, BERTimbau |
| **Decoder-only** | Left-to-right autoregressive | Text, code, SQL, or SMILES generation | GPT-2, Qwen2.5, Llama 3.2 |

### Cost Structure: From Scratch vs. Pretrained Open Source

Training from scratch (the big-tech path) carries high costs in **development** (data collection, cleaning, EDA, design, experimentation), high and uncertain **training** cost, and the highest long-term cost in **deployment and inference**. Starting from an **open-source pretrained model** drastically reduces training cost, leaves data preparation significant, and leaves **deployment and inference challenges unchanged** — which is why inference optimization and serving are the core focus of the rest of the book.

### Risks of Closed-Source Generalist LLMs

- **Privacy and security:** prompts leave the corporate network (e.g., Samsung 2023 incident) and rely on third-party infrastructure.
- **Operations:** silent model version drift and unpredictable per-token pricing.
- **Governance:** opaque training data and weights block reproducibility, interpretability, copyright auditing, and sector compliance.
- **Content quality:** intrinsic and extrinsic hallucinations, biases, filter false positives, and unsafe generated code.

### Transfer Learning Strategies

| Strategy | What Changes | Trade-offs |
|---|---|---|
| **Full fine-tuning** | All model weights updated | Strong under large domain shift, but high compute cost and risk of catastrophic forgetting |
| **Partial fine-tuning** | Only selected layers unfrozen | Cheaper than full fine-tuning, but requires tuning which layers to unfreeze; still risks overfitting and forgetting |
| **PEFT (e.g., LoRA)** | Base weights frozen; small trainable adapters added | Very few trainable parameters, avoids catastrophic forgetting, swappable adapters, slight runtime overhead |

---

## Chapter 2 · Tuning for a Specific Domain

Domain specialization spans a spectrum from minimal to full model modification:

1. **Prompt engineering** (weights untouched): instructions, few-shot examples, chain-of-thought.
2. **RAG** (weights untouched): retrieve relevant external chunks from a vector index and inject them into the prompt.
3. **PEFT / LoRA** (small adapters trained): freeze base weights and train low-rank updates.
4. **Full fine-tuning** (all weights updated): continue training the entire model on domain data.

### Data Preparation Pipeline

In Hugging Face `transformers`, encoder classification (`BertForSequenceClassification`) and decoder completion (`GPT2LMHeadModel`) follow the same five-step pipeline:

```mermaid
flowchart LR
    A["1. Collect<br/>text + label"] --> B["2. Format<br/>special tokens"]
    B --> C["3. Tokenize<br/>padding & truncation"]
    C --> D["4. Tensor IDs<br/>input_ids + mask"]
    D --> E["5. Load<br/>split + DataLoader"]
```

### LoRA (Low-Rank Adaptation)

Instead of updating a full weight matrix `W_0` of shape `d x k`, LoRA freezes `W_0` and learns two low-rank matrices `B` (`d x r`) and `A` (`r x k`) with `r << min(d, k)`:

```text
h = W_0 * x + (alpha / r) * B * A * x
```

`B` is initialized to zero so the initial update is zero. Trainable parameters drop from `d * k` to `r * (d + k)` (for example, `d = k = 1024` and `r = 16` reduces 1,048,576 parameters to 32,768, or roughly 3%).

### Choosing Between RAG and Fine-Tuning

| Criterion | RAG | Fine-Tuning / PEFT |
|---|---|---|
| **Fresh or changing knowledge** | Ideal — updates via index without retraining | Requires a new training cycle |
| **Complex domain patterns** | Extra context cannot teach a missing task skill | Learns domain jargon, structure, and conventions |
| **Cost and engineering** | Generally lower, but needs vector DB + data pipeline | Higher ML engineering; PEFT narrows the cost gap |
| **Interpretability** | High — answers trace back to retrieved passages | Lower — depends on careful dataset curation |
| **Hallucinations** | Stronger against generic factual errors | Stronger against domain-specific errors |

---

## Hands-On Experiment · Specializing BERTimbau with LoRA

The accompanying notebook ([`notebook-geraldo-cap1e2.ipynb`](https://github.com/luizpaulobarroca/IAG-2026-SLM/blob/docs/slm-profiling-wiki-20261125/chapters/01-02-slm-and-domain-specialization/notebook-geraldo-cap1e2.ipynb)) specializes a Portuguese encoder SLM for 3-class sentiment analysis (`positive`, `neutral`, `negative`):

- **Base model:** `neuralmind/bert-base-portuguese-cased` (BERTimbau), **108,925,443 parameters** (~109M — ~64x smaller than a 7B LLM).
- **Dataset:** `tyqiangz/multilingual-sentiments` (`portuguese` split: 1,839 train / 500 test evaluated, `max_length = 128`, `SEED = 42`).
- **LoRA configuration:** `r = 8`, `lora_alpha = 16` (`alpha/r = 2`), `lora_dropout = 0.1`, `target_modules = ["query", "value"]`, `modules_to_save = ["classifier"]`, `TaskType.SEQ_CLS`.
- **Trainable parameters:** **297,219 of 109,222,662 (0.27%)**; all remaining weights stay frozen.
- **Training:** 5 epochs, batch size 16, learning rate `2e-4`, CPU execution (`train_runtime = 378.2 s`, final `train_loss = 0.898`).

### Recorded Results

| Phase | Trainable Scope | Accuracy | Macro F1 |
|---|---|---:|---:|
| **Baseline** (unspecialized head) | None | 33.8% | 16.9% |
| **LoRA** (adapters + classifier head) | 0.27% of parameters | **70.0%** | **70.1%** |

Specializing less than 1% of the weights yielded **+53.2 percentage points in Macro F1** and **+36.2 percentage points in Accuracy** on Portuguese sentiment classification.
