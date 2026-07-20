# Phase 6 — Context Engineering

The **Context Package** gives the LLM everything it needs to answer support
tickets accurately and safely, without stuffing the whole knowledge base into
every prompt.

## Package contents
| Component | File(s) |
|---|---|
| System Instructions | `src/context/system_instructions.md` |
| Business Rules | `src/context/business_rules.md` |
| Product Documentation (chunked) | `src/context/product_docs/*.md` |
| Prompt Templates | `src/context/prompt_templates.py` |
| RAG (embed → retrieve) | `src/context/rag.py` |

## Prompt templates (reusable)
`classify`, `summarize`, `root_cause`, `respond` — each returns a `messages`
list, injects the system instructions, and accepts an optional **Retrieved
Context** block so the same template works with or without RAG.

## Context Compression
Documentation is large; context windows and cost are finite. We compress before
sending to the LLM using a layered strategy:

1. **Retrieve, don't stuff** — send only the top-k relevant chunks (RAG) instead
   of the entire knowledge base. This is the single biggest reduction.
2. **Chunk-level filtering** — drop chunks below a similarity threshold
   (`min_score`) so irrelevant passages never enter the prompt.
3. **Extractive trimming** — keep the matched sub-section (e.g. just the "FAQs"
   of the Payments doc), not the whole file.
4. **Summarization / distillation** — for very long chunks, pre-summarize into a
   compact fact list at index-build time (offline), so runtime prompts stay small.
5. **Deduplication** — collapse repeated boilerplate (policy lines, headers)
   across chunks.
6. **Token budgeting** — cap retrieved context to a fixed token budget; if the
   top-k exceeds it, keep the highest-scoring chunks first.

Net effect: a 10k+ token doc set becomes a few hundred tokens of *relevant*
context per ticket.

## Context Chunking
Each product-doc file is one **logical chunk** aligned to a product domain, and
is further split into sub-sections (`## Features`, `## FAQs`, `## Known Issues`,
`## Error Codes`, `## API`, `## User Manual`) so retrieval returns focused
passages. Logical chunks:

- **Authentication** (AuthGuard) — login, SSO, 2FA, password reset
- **Payments** (PayFlow) — billing, invoices, refunds policy
- **Reports** (InsightHub) — exports, scheduling
- **Dashboard** (CloudSync/TeamBoard) — widgets, sync
- **User Management** (Workspace/DataPipe) — members, roles, account changes

`rag.py` indexes 35 sub-section chunks across these five domains.

## RAG Design

```
     Customer Question / Ticket
                │
                ▼
      Embedding Generation           (TF-IDF vector; swap for a real
                │                      embedding model in production)
                ▼
        Vector Database               (TF-IDF matrix over doc chunks,
                │                      persisted via joblib)
                ▼
       Similarity Search              (cosine similarity, top-k + threshold)
                │
                ▼
       Retrieved Context              (focused doc sub-sections)
                │
                ▼
   LLM  ◄── System Instructions + Business Rules + Prompt Template
                │
                ▼
          Final Response  ──►  Evaluation Harness (Phase 7)
```

### Production swap-in
Replace `_Embedder`/`TfidfVectorizer` in `rag.py` with a dense embedding model
(OpenAI `text-embedding-3-small`, Cohere, or `sentence-transformers`) and the
in-memory matrix with a vector DB (FAISS, Chroma, pgvector). The
`build_index()` / `retrieve()` interface is unchanged, so nothing else moves.
