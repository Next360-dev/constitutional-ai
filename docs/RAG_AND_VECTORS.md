# RAG and Vector Concepts for Nyaya AI

A complete, concept-first guide to Retrieval-Augmented Generation (RAG) and vector search, written for this project. It starts from first principles, explains every moving part, and ends with a concrete plan for taking Nyaya AI from its current rule lookup to a real vector-based RAG pipeline.

---

## Table of Contents

1. [Why this document exists](#1-why-this-document-exists)
2. [The problem RAG solves](#2-the-problem-rag-solves)
3. [What RAG is](#3-what-rag-is)
4. [Vectors and embeddings](#4-vectors-and-embeddings)
5. [Similarity and distance metrics](#5-similarity-and-distance-metrics)
6. [Vector databases and indexes](#6-vector-databases-and-indexes)
7. [The two pipelines: ingestion and query](#7-the-two-pipelines-ingestion-and-query)
8. [Chunking strategies](#8-chunking-strategies)
9. [Retrieval strategies](#9-retrieval-strategies)
10. [Prompt assembly and grounding](#10-prompt-assembly-and-grounding)
11. [Evaluating a RAG system](#11-evaluating-a-rag-system)
12. [Failure modes and fixes](#12-failure-modes-and-fixes)
13. [Where Nyaya AI is today](#13-where-nyaya-ai-is-today)
14. [Target architecture for Nyaya AI](#14-target-architecture-for-nyaya-ai)
15. [Implementation sketch with Chroma](#15-implementation-sketch-with-chroma)
16. [Legal-domain considerations](#16-legal-domain-considerations)
17. [Roadmap](#17-roadmap)
18. [Glossary](#18-glossary)
19. [Further reading](#19-further-reading)

---

## 1. Why this document exists

Nyaya AI reviews Indian government procurement decisions against the Constitution (Articles 14 and 19) and the General Financial Rules 2017 (GFR). Its answers are only as trustworthy as the legal text the model sees while answering.

A language model on its own can quote a rule number that does not exist or state a threshold that is wrong. For a legal-compliance tool, that is the worst failure possible. RAG is the standard technique for preventing it: instead of asking the model to remember the law, we **look the law up and hand it to the model** at question time.

This document explains that technique end to end, so anyone on the team can reason about the design, debug it, and extend it.

---

## 2. The problem RAG solves

Large language models (LLMs) have four limits that matter here.

| Limit | What it means | Why it hurts Nyaya AI |
|---|---|---|
| **Knowledge cutoff** | The model knows nothing after its training data ends. | GFR amendments and new office memorandums are invisible to it. |
| **Hallucination** | The model produces fluent text that is false. | An invented "GFR Rule 175(b)" looks real and misleads a reviewer. |
| **No private data** | The model never saw your documents. | Tender documents, CVC circulars and ministry orders are not in its weights. |
| **No citations** | The model cannot point to a source. | A legal review without a citation is not auditable. |

Three ways to address this:

1. **Prompt stuffing.** Paste all the law into every prompt. Works for tiny corpora, fails when the corpus exceeds the context window, and gets expensive and noisy quickly.
2. **Fine-tuning.** Train the model on the documents. Good for style and behavior, poor for facts: it is costly, goes stale, cannot cite, and still hallucinates.
3. **RAG.** Keep the documents outside the model, retrieve only the relevant passages per question, and pass them in. Cheap to update, citable, and auditable.

For a legal domain where sources change and citations are mandatory, RAG is the right default.

---

## 3. What RAG is

**Retrieval-Augmented Generation** combines two systems:

- A **retriever** that finds the passages most relevant to a question.
- A **generator** (the LLM) that writes an answer using those passages as evidence.

```
                +-------------------+
 User question  |                   |   top-k passages
 -------------> |     RETRIEVER     | ----------------+
                | (search the law)  |                 |
                +-------------------+                 v
                                              +----------------+
                                              |  PROMPT BUILDER|
                                              | question +     |
                                              | passages +     |
                                              | instructions   |
                                              +--------+-------+
                                                       |
                                                       v
                                              +----------------+
                                              |   LLM (Gemma)  |
                                              +--------+-------+
                                                       |
                                                       v
                                         Answer + citations to passages
```

The key shift: the model is no longer a memory, it is a **reader and reasoner** over evidence you control.

### The three letters

- **R (Retrieval):** find relevant text from an external knowledge base.
- **A (Augmented):** add that text to the prompt.
- **G (Generation):** the model writes the response conditioned on the added text.

---

## 4. Vectors and embeddings

### 4.1 The core idea

Computers cannot compare meaning directly. They can compare numbers. An **embedding model** converts text into a list of numbers (a **vector**) such that texts with similar meaning land near each other in space.

```
"MSME preference in tenders"      -> [ 0.12, -0.48, 0.91, ... 384 numbers ]
"Preference for small enterprises" -> [ 0.10, -0.45, 0.88, ... 384 numbers ]   (close)
"Monsoon rainfall in Kerala"       -> [-0.77,  0.30, 0.02, ... 384 numbers ]   (far)
```

Keyword search would miss the first two being related if they shared few words. Vector search finds them because the **meaning** is encoded, not just the spelling.

### 4.2 What a vector is, concretely

A vector is an ordered list of floating-point numbers. The count of numbers is its **dimensionality**.

| Model | Dimensions | Notes |
|---|---|---|
| `all-MiniLM-L6-v2` | 384 | Small, fast, English. Common default with sentence-transformers. |
| `all-mpnet-base-v2` | 768 | Higher quality, slower. |
| `multilingual-e5-base` | 768 | Handles Hindi, Telugu and other Indian languages alongside English. |
| `bge-m3` | 1024 | Multilingual, supports long text. |
| Hosted APIs | 768 to 3072 | Higher cost, no local compute. |

Each dimension on its own has no human-readable meaning. Meaning emerges from the **pattern across all dimensions** together.

### 4.3 How embedding models are trained

Most modern embedding models are transformers trained with **contrastive learning**:

1. Collect pairs of texts that should be close (a question and its answer, a title and its body).
2. Push those pairs closer together in vector space.
3. Push unrelated pairs apart.

After millions of examples, the space organizes itself so that semantic closeness equals geometric closeness.

### 4.4 Embedding properties that matter

- **Deterministic:** the same text and model always give the same vector.
- **Model-locked:** vectors from different models live in different spaces and must never be mixed. If you change the embedding model, you must **re-embed everything**.
- **Length-limited:** each model has a maximum input size (for example 256 or 512 tokens). Longer text is truncated, which is a main reason we chunk.
- **Language-aware:** an English-only model performs poorly on Hindi or Telugu text. Choose a multilingual model if the corpus or queries are multilingual.
- **Domain-sensitive:** general models can be weak on legal jargon. Evaluate on your own questions.

### 4.5 Dense versus sparse vectors

| Type | Looks like | Strength | Weakness |
|---|---|---|---|
| **Dense** | 384 numbers, mostly nonzero | Captures meaning and paraphrase | Can miss exact identifiers like "Rule 161" |
| **Sparse** (BM25, TF-IDF) | Huge vector, mostly zeros, one slot per word | Exact term matching, great for rule numbers and names | No understanding of synonyms |

Legal text needs both. That is why **hybrid retrieval** (section 9.3) is recommended for Nyaya AI.

---

## 5. Similarity and distance metrics

Retrieval ranks stored vectors by how close they are to the query vector. The metric defines "close".

### 5.1 Cosine similarity

Measures the **angle** between two vectors, ignoring their length.

```
cos(A, B) = (A . B) / (|A| x |B|)
```

- `1.0` means the same direction (very similar meaning).
- `0.0` means unrelated.
- `-1.0` means opposite.

This is the most common choice for text embeddings.

### 5.2 Dot product

```
A . B = sum(Ai x Bi)
```

If vectors are **normalized to length 1**, the dot product equals cosine similarity and is faster. Many models output normalized vectors by default.

### 5.3 Euclidean (L2) distance

```
d(A, B) = sqrt( sum( (Ai - Bi)^2 ) )
```

Straight-line distance. Smaller means closer. For normalized vectors it ranks the same as cosine.

### 5.4 Which one to use

Use the metric the embedding model was trained for. For sentence-transformers models that is usually cosine. In Chroma, set it explicitly when creating the collection (`hnsw:space` of `cosine`), because the default is L2.

---

## 6. Vector databases and indexes

### 6.1 Why not a normal database

Finding the nearest vectors by checking every stored vector (**brute force** or **flat search**) is exact but costs `O(N)` per query. With a few hundred legal chunks that is fine. With millions it is too slow.

A **vector database** stores vectors with metadata and builds an **index** that finds near neighbors fast, trading a small amount of accuracy for large speed gains. This is **Approximate Nearest Neighbor (ANN)** search.

### 6.2 Common index types

| Index | How it works | Trade-off |
|---|---|---|
| **Flat** | Compare against everything. | Exact, slow at scale. Fine for under roughly 50k vectors. |
| **HNSW** (Hierarchical Navigable Small World) | A layered graph. Search starts at a sparse top layer and descends to denser layers, hopping toward closer nodes. | Fast and accurate, uses more memory. Chroma's default. |
| **IVF** (Inverted File) | Cluster vectors, search only the nearest clusters. | Lower memory, needs tuning of cluster counts. |
| **PQ** (Product Quantization) | Compress vectors into short codes. | Big memory savings, some accuracy loss. |

HNSW intuition: it is like navigating a country by first taking highways (top layer) to the right region, then main roads, then local streets to the exact address.

### 6.3 Options

| Store | Type | Good for |
|---|---|---|
| **Chroma** | Embedded or server, Python-first | Prototypes and small to mid corpora. **Already in this project's `requirements.txt`.** |
| **FAISS** | Library, in-memory | Raw speed, research, custom pipelines. |
| **Qdrant** | Server, Rust | Production, rich metadata filtering. |
| **pgvector** | Postgres extension | When you already run Postgres and want one datastore. |
| **Weaviate / Milvus / Pinecone** | Server or managed | Large scale and managed operations. |

For Nyaya AI's expected corpus size, Chroma is sufficient. Revisit if the corpus grows past a few million chunks or needs multi-tenant filtering at scale.

### 6.4 What a stored record contains

```
{
  id:        "gfr2017-rule-161-chunk-02",
  embedding: [0.12, -0.48, ... ],          # the vector
  document:  "Micro and Small Enterprises shall be given preference...",
  metadata:  {
      source:   "GFR 2017",
      rule:     "161",
      title:    "MSME Preference",
      page:     84,
      version:  "2017 (amended 2022)",
      doc_type: "rule"
  }
}
```

The **metadata** is what makes legal RAG auditable. It powers citations and filtering.

---

## 7. The two pipelines: ingestion and query

Every RAG system is two separate flows that meet at the vector store.

### 7.1 Ingestion (offline, run when documents change)

```
 Source docs        Parse         Clean         Chunk          Embed          Store
 (PDF, HTML)  -->  to text  -->  normalize --> into pieces --> to vectors --> in vector DB
                                                                             + metadata
```

Steps in detail:

1. **Collect.** GFR 2017 PDF, Constitution text, CVC manuals, Ministry of Finance office memorandums, GeM rules.
2. **Parse.** Extract text from PDFs. Scanned pages need OCR. Preserve headings, rule numbers and tables.
3. **Clean.** Remove headers, footers, page numbers, hyphenation artifacts, duplicate whitespace.
4. **Chunk.** Split into retrievable units (section 8).
5. **Enrich.** Attach metadata: source, rule number, page, effective date, document type.
6. **Embed.** Run each chunk through the embedding model.
7. **Store.** Write vectors, text and metadata into the vector DB.

### 7.2 Query (online, run for every review)

```
 Case details  --> Build query --> Embed query --> Search vector DB --> Rerank --> Top-k chunks
                                                    (+ metadata filter)

 Top-k chunks + case + instructions --> Prompt --> LLM --> Answer with citations --> Verify
```

Steps in detail:

1. **Form the query.** From the procurement case (value, method, vendor type, justification), write one or several search queries.
2. **Embed the query** with the same model used at ingestion.
3. **Search.** Retrieve the top candidates by similarity, optionally filtered by metadata.
4. **Rerank** to improve precision (section 9.4).
5. **Assemble the prompt** with the selected chunks and labels.
6. **Generate** with the LLM.
7. **Verify** that every citation in the answer exists in the retrieved set.

---

## 8. Chunking strategies

Chunking is the single most influential design decision in a RAG system. Chunks that are too large dilute meaning. Chunks that are too small lose context.

### 8.1 The trade-off

| Chunk too small | Chunk too large |
|---|---|
| Fragment lacks context ("it shall apply" with no subject) | Vector blurs several topics together |
| Many near-duplicate hits | Retrieved text wastes prompt space |
| High precision, low recall of context | High recall, low precision |

### 8.2 Strategies

| Strategy | Description | Fit for legal text |
|---|---|---|
| **Fixed size** | Every N tokens with overlap. | Simple baseline, cuts through rules mid-sentence. |
| **Recursive** | Split on paragraphs, then sentences, then words until size fits. | Good general default. |
| **Structure-aware** | Split on headings, rule numbers, clauses, articles. | **Best for law.** One rule equals one chunk, sub-clauses stay attached. |
| **Semantic** | Split where embedding similarity between sentences drops. | Useful for unstructured memos. |
| **Parent-child** | Embed small child chunks, return the larger parent for context. | Strong for sub-clauses that need the parent rule. |
| **Sliding window with overlap** | Neighboring chunks share 10 to 20 percent text. | Prevents a fact being cut across a boundary. |

### 8.3 Recommended approach for Nyaya AI

- Use **structure-aware chunking**: one GFR rule per chunk, keeping its sub-rules `(i)`, `(ii)`, `(a)`, `(b)` inside it.
- If a rule exceeds the embedding model's limit, split it by sub-clause and store the parent rule id in metadata.
- Prefix each chunk with a **context header** such as `GFR 2017 | Chapter 6 | Rule 161 | MSME Preference:` before embedding. This makes the vector aware of where the text sits and improves both retrieval and citation.
- Target 200 to 500 tokens per chunk, with 10 to 15 percent overlap for unstructured documents.

### 8.4 Tables and numbers

Thresholds (for example the 25 lakh limit) often live in tables. Flatten tables into sentences ("For estimated value of 25 lakh rupees and above, open tender is mandatory") before embedding, because raw table text embeds poorly.

---

## 9. Retrieval strategies

### 9.1 Top-k search

Return the `k` nearest chunks. Typical `k` is 3 to 8 for the final prompt. Retrieve more candidates first (for example 20), then narrow.

### 9.2 Metadata filtering

Restrict the search before ranking. Examples for Nyaya AI:

- Only `doc_type = "rule"` for threshold questions.
- Only documents effective on the tender date.
- Only `source = "GFR 2017"` when the case cites it.

Filtering by metadata is cheap and removes whole classes of wrong answers.

### 9.3 Hybrid search (dense plus sparse)

Run a vector search and a keyword (BM25) search, then merge the rankings, commonly with **Reciprocal Rank Fusion (RRF)**:

```
score(doc) = sum over rankers of  1 / (k + rank_in_that_ranker)      (k is often 60)
```

Why it matters here: a query containing "Rule 161" or "L1+15%" is an exact-match problem that BM25 handles well, while "preference for small vendors" is a meaning problem that vectors handle well. Hybrid covers both.

### 9.4 Reranking

A fast retriever returns candidates. A **cross-encoder reranker** then reads each (query, chunk) pair together and scores relevance much more accurately, at higher cost. Pipeline: retrieve 20, rerank, keep the best 5.

Bi-encoder versus cross-encoder:

| | Bi-encoder (embedding) | Cross-encoder (reranker) |
|---|---|---|
| Input | Query and doc embedded separately | Query and doc read together |
| Speed | Very fast, precomputable | Slow, per pair |
| Accuracy | Good | Better |
| Role | First-stage retrieval | Second-stage precision |

### 9.5 Query transformation

Raw case text is a poor search query. Improve it:

- **Query rewriting.** Turn "Dept awarded Rs 40L work to single vendor, no tender" into "single source procurement justification and open tender requirement above 25 lakh".
- **Multi-query.** Generate several phrasings, retrieve for each, merge the results.
- **HyDE (Hypothetical Document Embeddings).** Have the LLM write a hypothetical answer, embed that, and search with it. Helps when questions and documents are phrased differently.
- **Decomposition.** Split a complex case into sub-questions (value threshold, MSME preference, justification) and retrieve for each.

### 9.6 MMR (Maximal Marginal Relevance)

Selects results that are both relevant to the query and **different from each other**, avoiding five near-identical chunks. Useful when many rules overlap.

---

## 10. Prompt assembly and grounding

Retrieval only helps if the prompt makes the model **use** it faithfully.

### 10.1 Anatomy of a grounded prompt

```
SYSTEM:
  You are a procurement compliance reviewer. Answer using ONLY the sources below.
  Cite each claim as [S1], [S2]. If the sources do not support an answer, say
  "Not found in the provided sources." Do not use outside knowledge for legal rules.

SOURCES:
  [S1] GFR 2017, Rule 161 (MSME Preference): "Micro and Small Enterprises shall..."
  [S2] GFR 2017, Rule 149 (Open Competitive Bidding): "Open tender inquiry is..."
  [S3] Constitution of India, Article 14: "State shall not deny equality..."

CASE:
  Estimated value: Rs 40,00,000. Method: single source. Vendor: non-MSME. ...

TASK:
  Assess compliance. List each violation, the rule violated, and the citation.
```

### 10.2 Grounding rules that reduce hallucination

- Instruct the model to answer **only** from sources and to abstain when unsure.
- Give each source a **stable label** so citations are checkable.
- Place the most relevant sources **first and last**. Models attend less to the middle of long contexts ("lost in the middle").
- Keep the context short and relevant. More text is not better.
- Ask for **structured output** (JSON with `claim`, `rule`, `source_id`) so citations can be validated programmatically.

### 10.3 Citation verification

After generation, check that every `source_id` the model cites was actually in the retrieved set, and that quoted text appears in that source. Reject or flag answers that cite sources they were never given.

### 10.4 Context window budgeting

```
context window  =  system prompt + sources + case + task + room for the answer
```

Count tokens before sending. If sources overflow, drop the lowest-ranked ones rather than truncating mid-chunk.

---

## 11. Evaluating a RAG system

You cannot improve what you do not measure. Evaluate **retrieval** and **generation** separately.

### 11.1 Build a gold set

Write 50 to 200 realistic questions with the correct source chunks and the correct answer. For Nyaya AI, examples:

- "Is open tender mandatory for a 30 lakh purchase?" expects Rule 149.
- "What is the MSME price-match band?" expects Rule 161, L1 plus 15 percent.
- "When is single source procurement allowed?" expects Rule 166.

### 11.2 Retrieval metrics

| Metric | Question it answers |
|---|---|
| **Recall@k** | Did the correct chunk appear in the top k? (Most important.) |
| **Precision@k** | What fraction of the top k were relevant? |
| **MRR** (Mean Reciprocal Rank) | How high did the first correct chunk rank? |
| **nDCG** | How good is the whole ranking, weighting higher positions more? |

If recall is low, the generator cannot succeed no matter how good the model is.

### 11.3 Generation metrics

| Metric | Meaning |
|---|---|
| **Faithfulness / groundedness** | Is every claim supported by the retrieved sources? |
| **Answer relevance** | Does the answer address the question? |
| **Citation accuracy** | Do the cited sources actually support each claim? |
| **Context precision** | How much of the supplied context was needed? |

These can be scored by humans, by an LLM judge, or with frameworks such as Ragas or TruLens.

### 11.4 Regression testing

Store the gold set in the repo. Run it in CI whenever the chunker, embedding model, prompts or corpus change, and fail the build if recall or faithfulness drops.

---

## 12. Failure modes and fixes

| Symptom | Likely cause | Fix |
|---|---|---|
| Correct rule never retrieved | Bad chunking, wrong embedding model, no keyword match | Structure-aware chunks, add BM25 hybrid, test multilingual model |
| Rule retrieved but answer ignores it | Prompt does not force grounding, source buried mid-context | Stronger instructions, reorder sources, shorter context |
| Confident answer with fake citation | No citation check | Validate citations against retrieved ids |
| Outdated rule quoted | Old version still indexed | Version metadata, filter by effective date, re-ingest on change |
| Near-duplicate results crowd the top | Overlapping chunks, no diversity | MMR, dedupe at ingestion |
| Number or threshold wrong | Table text embedded poorly | Flatten tables into sentences |
| Slow queries | Flat search at scale, cold model load | ANN index, load model once at startup, cache embeddings |
| Wrong results after a model swap | Mixed embedding spaces | Re-embed the whole corpus, version the collection name |
| Hindi or Telugu queries fail | English-only embedding model | Use a multilingual embedding model |

---

## 13. Where Nyaya AI is today

An honest picture of the current code, so the plan below starts from facts.

**What exists**

- `backend/rag/knowledge_base.py` holds a Python dictionary `GFR_RULES` (rules 149, 150, 161, 166) and `CONSTITUTIONAL_ARTICLES` (Articles 14 and 19).
- `get_relevant_rules(estimated_value, procurement_method)` selects entries with plain `if` statements (a value threshold and a `single_source` check) and joins them into a text block.
- `backend/main.py` calls `get_relevant_rules(...)` and puts the result into the agent prompts.
- `backend/requirements.txt` already lists `chromadb` and `sentence-transformers`.
- `backend/config.py` already defines `CHROMA_PATH`.

**What this means in RAG terms**

| RAG component | Current state |
|---|---|
| Document ingestion | None. Rules are typed into source code. |
| Chunking | None. One dictionary entry per rule. |
| Embeddings | Not used. |
| Vector store | Not used, although the dependency is installed. |
| Retrieval | **Rule-based routing**, not similarity search. |
| Augmentation | Yes. Retrieved text is injected into the prompt. |
| Generation | Yes. Local Gemma through Ollama. |
| Citation verification | None. |
| Evaluation | None. |

So the project already implements the **A and G** of RAG and a deterministic stand-in for the **R**. That is a legitimate starting point: for four rules, a lookup table is simple and perfectly reliable. It stops scaling the moment the corpus grows to the full GFR (hundreds of rules), plus CVC guidelines, GeM terms, court judgments and amendments.

**Limitations of the current approach**

- Only 6 hardcoded passages. Anything outside them cannot be cited.
- Selection logic must be hand-written for every new rule.
- No way to find a relevant passage the developer did not anticipate.
- No source page, version or effective-date information.
- Updating the law means editing code and redeploying.

---

## 14. Target architecture for Nyaya AI

```
                      OFFLINE INGESTION
 +-----------+   +---------+   +-------------+   +-----------+   +------------------+
 | Legal PDFs|-->| Parser  |-->| Structure-  |-->| Embedding |-->| Chroma collection|
 | GFR, CVC, |   | + OCR   |   | aware chunk |   | model     |   | vectors + text + |
 | Articles  |   | + clean |   | + metadata  |   | (multi-   |   | metadata         |
 +-----------+   +---------+   +-------------+   | lingual)  |   +--------+---------+
                                                 +-----------+            |
                                                                          |
                         ONLINE QUERY                                     |
 +-----------+   +-------------+   +-----------+   +------------+         |
 | Case form |-->| Query       |-->| Hybrid    |-->| Reranker   |<--------+
 | (value,   |   | builder     |   | retrieval |   | (top 5)    |
 | method..) |   | (rewrite /  |   | dense+BM25|   +-----+------+
 +-----------+   |  multi-q)   |   | + filters |         |
                 +-------------+   +-----------+         v
                                                +------------------+
                                                | Prompt builder   |
                                                | labelled sources |
                                                +--------+---------+
                                                         v
                                              +---------------------+
                                              | Agents (Gemma/Ollama)|
                                              | Prosecutor, Defense, |
                                              | Judge, ...           |
                                              +----------+----------+
                                                         v
                                              +---------------------+
                                              | Citation verifier   |
                                              +----------+----------+
                                                         v
                                              Verdict + checked citations
```

### Design decisions

| Decision | Recommendation | Reason |
|---|---|---|
| Vector store | Chroma (persistent) | Already a dependency, enough for this corpus size. |
| Embedding model | Multilingual (`multilingual-e5-base` or `bge-m3`) | Procurement notices and queries can mix languages. Start with `all-MiniLM-L6-v2` only for a quick prototype. |
| Distance metric | Cosine | Matches how these models are trained. |
| Chunking | One rule per chunk with a context header | Matches how lawyers cite. |
| Retrieval | Dense plus BM25 with RRF, then rerank | Rule numbers need exact match, intent needs semantics. |
| Safety net | Keep the current rule-based lookup as a **guaranteed baseline** | Rules that must always apply (Articles 14 and 19, MSME rule) are injected regardless of similarity. |
| Output | Structured JSON with source ids | Enables automatic citation checks. |

Keeping the deterministic baseline is deliberate. Retrieval is probabilistic. For rules that must never be missed, combine **forced inclusion** with **similarity-retrieved extras**.

---

## 15. Implementation sketch with Chroma

This is illustrative code showing the shape of the system. It is not yet wired into the repo.

### 15.1 Ingestion

```python
# backend/rag/ingest.py
import chromadb
from sentence_transformers import SentenceTransformer

MODEL_NAME = "intfloat/multilingual-e5-base"
COLLECTION = "legal_corpus_v1_e5base"   # version the name with the model

model = SentenceTransformer(MODEL_NAME)
client = chromadb.PersistentClient(path="./chroma_db")
col = client.get_or_create_collection(
    name=COLLECTION,
    metadata={"hnsw:space": "cosine"},   # default is L2, set cosine explicitly
)

def ingest(chunks: list[dict]) -> None:
    """chunks: [{id, text, source, rule, title, page, doc_type, effective_from}]"""
    texts = [f"passage: {c['source']} | Rule {c['rule']} | {c['title']}: {c['text']}"
             for c in chunks]                         # e5 expects the "passage: " prefix
    vectors = model.encode(texts, normalize_embeddings=True).tolist()
    col.upsert(
        ids=[c["id"] for c in chunks],
        embeddings=vectors,
        documents=[c["text"] for c in chunks],
        metadatas=[{k: c[k] for k in
                    ("source", "rule", "title", "page", "doc_type", "effective_from")}
                   for c in chunks],
    )
```

### 15.2 Retrieval

```python
# backend/rag/retrieve.py
def retrieve(query: str, k: int = 5, doc_type: str | None = None):
    qvec = model.encode([f"query: {query}"], normalize_embeddings=True).tolist()
    where = {"doc_type": doc_type} if doc_type else None
    res = col.query(query_embeddings=qvec, n_results=k, where=where)
    return [
        {"id": i, "text": d, "meta": m, "distance": dist}
        for i, d, m, dist in zip(res["ids"][0], res["documents"][0],
                                 res["metadatas"][0], res["distances"][0])
    ]
```

Notes:

- E5 models expect the literal prefixes `query: ` and `passage: `. Forgetting them quietly degrades quality.
- With cosine space in Chroma, `distance = 1 - cosine_similarity`, so smaller is closer.
- Load the model once at application startup, not per request.

### 15.3 Prompt assembly with citations

```python
def build_context(chunks: list[dict]) -> tuple[str, dict]:
    labelled, index = [], {}
    for n, c in enumerate(chunks, start=1):
        sid = f"S{n}"
        index[sid] = c
        m = c["meta"]
        labelled.append(f"[{sid}] {m['source']}, Rule {m['rule']} ({m['title']}): {c['text']}")
    return "\n\n".join(labelled), index
```

### 15.4 Citation check

```python
import re

def verify_citations(answer: str, index: dict) -> list[str]:
    cited = set(re.findall(r"\[(S\d+)\]", answer))
    return sorted(cited - index.keys())   # ids the model invented
```

An empty list means every citation points to a real retrieved source.

---

## 16. Legal-domain considerations

- **Authority and versioning.** Laws are amended. Store `effective_from` and `superseded_by`, and answer using the version in force on the tender date.
- **Source hierarchy.** The Constitution outranks statutes, which outrank rules, which outrank circulars. Encode `authority_level` in metadata and let the prompt prefer higher authority on conflict.
- **Exact wording matters.** Show quoted text in the UI next to the citation so a human can verify. Never paraphrase a threshold from memory.
- **Abstention is a feature.** "Not found in the provided sources" is the correct answer when retrieval finds nothing relevant. Penalize confident answers without support.
- **Multilingual reality.** Many notices and orders are in regional languages. Plan for a multilingual embedding model and, where needed, translation at ingestion with the original kept in metadata.
- **Not legal advice.** The system supports human review. It does not replace a qualified procurement officer or counsel. State this in the UI.
- **Provenance and audit trail.** Log, for every review: the query, retrieved chunk ids, scores, prompt version, model version and final answer. This makes each decision reproducible.
- **Data handling.** Running Gemma locally through Ollama keeps case data on the machine, which is a real advantage for sensitive procurement files. Preserve this property when adding components. Prefer local embedding and reranking models over hosted APIs unless data sensitivity is cleared.

---

## 17. Roadmap

A staged path from the current code to a full RAG system. Each stage is shippable on its own.

| Stage | Goal | Deliverable |
|---|---|---|
| **0. Baseline** | Freeze current behavior. | Keep `get_relevant_rules`, add tests asserting its output. |
| **1. Corpus** | Get real legal text in. | `data/` folder with GFR 2017 and Constitution text, a parser, a cleaning script. |
| **2. Ingest** | Index it. | `ingest.py` building a persistent Chroma collection with metadata. |
| **3. Retrieve** | Replace lookup with search. | `retrieve.py`, forced-inclusion list for Articles 14 and 19 and Rule 161. |
| **4. Cite** | Make answers checkable. | Labelled sources in prompts, JSON output, citation verifier, UI shows quoted source. |
| **5. Hybrid and rerank** | Raise recall and precision. | BM25 plus RRF, cross-encoder rerank. |
| **6. Evaluate** | Measure it. | Gold question set, recall@k and faithfulness script, CI check. |
| **7. Scale and update** | Keep it current. | Versioned collections, amendment ingestion, admin re-index command. |

Suggested first milestone: Stages 1 to 4 with the full GFR 2017 text and a 30-question gold set.

---

## 18. Glossary

| Term | Meaning |
|---|---|
| **RAG** | Retrieval-Augmented Generation. Fetch relevant text, add it to the prompt, then generate. |
| **Embedding** | A vector representing the meaning of a piece of text. |
| **Vector** | An ordered list of numbers. |
| **Dimension** | The length of a vector (for example 384). |
| **Vector database** | A store that saves vectors with metadata and searches by similarity. |
| **ANN** | Approximate Nearest Neighbor. Fast, slightly inexact similarity search. |
| **HNSW** | A graph-based ANN index with layered navigation. |
| **Cosine similarity** | Similarity based on the angle between two vectors. |
| **Chunk** | A piece of a document stored and retrieved as one unit. |
| **Top-k** | The `k` highest-ranked results. |
| **Metadata filter** | A condition on stored attributes applied during search. |
| **BM25** | A classic keyword ranking function. |
| **Hybrid search** | Combining keyword and vector search. |
| **RRF** | Reciprocal Rank Fusion. A way to merge several ranked lists. |
| **Reranker** | A model that rescores candidates by reading query and passage together. |
| **Cross-encoder** | The model type commonly used as a reranker. |
| **MMR** | Maximal Marginal Relevance. Picks relevant but diverse results. |
| **HyDE** | Search using an LLM-written hypothetical answer. |
| **Grounding** | Constraining the model to answer from supplied sources. |
| **Hallucination** | Fluent but unsupported or false model output. |
| **Faithfulness** | Whether every claim in an answer is supported by the sources. |
| **Recall@k** | Share of questions where the right chunk appears in the top k. |
| **Context window** | The maximum amount of text a model can read at once. |
| **GFR** | General Financial Rules, 2017, governing Indian government spending. |
| **L1** | The lowest valid bid in a tender. |
| **MSME** | Micro, Small and Medium Enterprises. |

---

## 19. Further reading

- Lewis et al., 2020. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (the original RAG paper).
- Reimers and Gurevych, 2019. *Sentence-BERT* (the basis of sentence-transformers).
- Malkov and Yashunin, 2016. *Efficient and Robust Approximate Nearest Neighbor Search Using HNSW Graphs*.
- Gao et al., 2022. *Precise Zero-Shot Dense Retrieval without Relevance Labels* (HyDE).
- Liu et al., 2023. *Lost in the Middle: How Language Models Use Long Contexts*.
- Cormack et al., 2009. *Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods*.
- Chroma documentation: https://docs.trychroma.com
- sentence-transformers documentation: https://www.sbert.net
- Ragas evaluation framework: https://docs.ragas.io
