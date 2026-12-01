# Ch. 13 · Retrieval-Augmented Generation (RAG) with LanceDB and Llama 3.2 3B

**Presenter:** Jordan Santos  
**Source material:** [Runnable notebook (`cap13_implementacao_rag.ipynb`)](https://github.com/luizpaulobarroca/IAG-2026-SLM/blob/docs/slm-profiling-wiki-20261125/chapters/13-rag/cap13_implementacao_rag.ipynb)  
**Book reference:** Guglielmo Iozzia, *Domain-Specific Small Language Models* (Manning, 2026), Chapter 13.

---

## Overview

Chapter 13 brings domain grounding and local SLM execution together in a complete **Retrieval-Augmented Generation (RAG)** pipeline. Instead of modifying model weights, the system extracts text from a Portuguese scientific paper PDF, splits it into sentence chunks, embeds each chunk into a local **LanceDB** vector database, retrieves the most relevant passages for a user query, and generates a grounded answer locally with **`Llama-3.2-3B-Instruct` (Q4_K_M GGUF)** via `llama-cpp-python`.

```mermaid
flowchart LR
    PDF["1. PDF Document<br/>PyMuPDF extraction"] --> CHUNK["2. Sentence Chunking<br/>spaCy Portuguese<br/>10 sentences / chunk"]
    CHUNK --> EMB["3. Embeddings<br/>intfloat/multilingual-e5-base<br/>(768-dim, CPU)"]
    EMB --> VDB["4. Vector Store<br/>LanceDB + PyArrow<br/>IVF_FLAT cosine index"]
    Q["User Query"] --> QEMB["Embed Query"]
    QEMB --> VDB
    VDB -->|"Top-k chunks"| PROMPT["5. ChatML / Llama 3<br/>Prompt Formatter"]
    PROMPT --> GEN["6. Local Generation<br/>Llama-3.2-3B-Instruct<br/>Q4_K_M via llama-cpp-python"]
```

---

## Step-by-Step Pipeline

### 1. PDF Ingestion and Text Preprocessing

- **Source document:** Portuguese SBCUP 2025 article (*"Monitoramento Inteligente de Tempo Real para Tráfego Urbano em Cidades Brasileiras"*, Loureiro, Guedes & Figueiredo — 10 pages, downloaded programmatically).
- **Extraction:** `PyMuPDF` (`fitz`) reads each page, normalizes line breaks, and collects per-page character, word, sentence, and approximate token statistics.
- **Sentence chunking:** `spacy.lang.pt.Portuguese` splits pages into sentences, which are grouped into chunks of **10 sentences** (`num_sentence_chunk_size = 10`), producing **27 chunks** (mean ~264 tokens, median ~271 tokens, min 43 tokens).
- **Filtering:** chunks with `<= 30` tokens are filtered out (`min_token_length = 30`) so short fragments or headers do not pollute vector search.

### 2. Multilingual Embeddings on CPU

Each surviving chunk is encoded into a **768-dimensional vector** using `SentenceTransformer("intfloat/multilingual-e5-base", device="cpu")` and persisted to CSV for reproducibility.

### 3. Vector Database Ingestion and Indexing (LanceDB)

- The chunk metadata (`page_number`, `chunk_char_count`, `chunk_word_count`, `chunk_token_count`, `sentence_chunk`) and 768-dim `float32` `embedding` column are loaded into a **PyArrow** table and written into a local **LanceDB** table (`paper_embeddings_table`).
- An **`IVF_FLAT`** vector index with **cosine** distance is created on the `embedding` column.
- Querying `"transporte rodoviário"` encodes the query with the same E5 model and retrieves the top-3 nearest chunks via `table.search(query_embedding, vector_column_name="embedding").limit(3)`.

### 4. Local Generation with `Llama-3.2-3B-Instruct-Q4_K_M`

- **Generator model:** `unsloth/Llama-3.2-3B-Instruct-GGUF` (`*Q4_K_M.gguf`, ~2.02 GB) loaded locally with `llama_cpp.Llama.from_pretrained(..., n_ctx=4096)`.
- **Prompt formatting:** `AutoTokenizer.from_pretrained("unsloth/Llama-3.2-3B-Instruct")` applies the official Llama 3 chat template around a Portuguese system/user prompt that injects the top-2 retrieved chunks (`results[0:2]`) and instructs the model to answer clearly in Brazilian Portuguese based on the provided context.
- **Recorded output for `"transporte rodoviário"`:** the model synthesizes facts directly from the retrieved context (citing that road transport accounts for 65% of cargo and passenger movement in Brazil and 78.1% of highways fall under municipal responsibility, referencing Moreira et al., 2018).

### Practical Implementation Notes

The executed notebook also surfaces two useful real-world warnings worth keeping in mind when updating dependencies:
- **Duplicate BOS token warning:** `apply_chat_template` already prepends `<|begin_of_text|>`, and `llama-cpp-python` warns when a duplicate leading BOS token is passed. Setting `add_special_tokens=False` (or letting `create_chat_completion` format messages) avoids this.
- **LanceDB `create_index` API deprecation:** newer LanceDB releases prefer the unified `IvfPq` / `config=` API over legacy `metric=` / `index_type=` keyword arguments.
