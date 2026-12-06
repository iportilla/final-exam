# 5350 Applied Deep Learning — Final Exam Lab
## Lost & Found Search: Keyword vs. Vector vs. Hybrid

**Points:** 25 · **Format:** individual, open-book, Jupyter notebook · **Submit:** your executed notebook (`.ipynb`) **and** an HTML or PDF export of it

---

## 1. Scenario

The parks' Lost & Found team logs every found item with a short free-text note written by a cast
member, for example *"Light pink cat-eye glasses, Prada"* or *"Star Wars MagicBand+, linked to guest account"*.
Guests describe their lost items in their own words: *"I lost my daughter's reading specs"* or
*"Apple laptop"*. The two descriptions rarely use the same words.

Your job is to build the search engine behind the Lost & Found desk with **Azure AI Search**, then
decide with evidence which retrieval method the team should use:

1. **Keyword search**: BM25 full-text ranking over an inverted index
2. **Vector search**: cosine similarity between text-embedding vectors (HNSW)
3. **Hybrid search**: keyword + vector, merged with Reciprocal Rank Fusion (RRF)

**Most of your grade (10 of 25 points) comes from comparing the three methods.**

```mermaid
flowchart LR
    G["Guest: 'Apple laptop'"] --> Q{Search method}
    Q -->|keyword| K["BM25<br/>matches the word 'laptop'"]
    Q -->|vector| V["Embedding<br/>understands Apple → MacBook"]
    Q -->|hybrid| H["RRF fusion<br/>of both ranked lists"]
    K --> R[(Found-item index<br/>500 records)]
    V --> R
    H --> R
    R --> C["Which method returns the<br/>guest's item first? → Part 5"]
```

---

## 2. What you are given

| File | Description |
|---|---|
| `disney_search_final_starter.ipynb` | Starter notebook with `# TODO` cells and self-check `assert` cells |
| `disney-500.csv` | 500 synthetic found-item records (no personal data) |
| `eval_queries.json` | 20 guest queries, each labelled with the `ItemId`s of the correct items |
| `.env.example` | Settings template: copy to `.env` and fill in the endpoints, API keys and index name |

### Dataset columns

| Column | Example | Notes |
|---|---|---|
| `ItemId` | `LF-2025-00042` | Unique; use it as the document key |
| `ReportDate` | `2025-07-14` | Date the item was logged |
| `Location` | `EPCOT` | Park / resort area |
| `ProductCodeDescription` | `Prescription glasses` | Item category entered by the cast member (66 values) |
| `Found Notes` | `Zenni eyeglasses, pink frames` | Free-text description: **the main search field** |
| `PredictedItemType1` / `PredictedItemType1Confidence` | `Prescription glasses` / `0.82` | A classifier's top guess |
| `PredictedItemType2` / `PredictedItemType2Confidence` | `Sunglasses` / `0.13` | The classifier's second guess |
| `Status` | `Unclaimed` | Unclaimed, Claimed, Returned to Guest, Shipped, Donated, Discarded |

---

## 3. Architecture

```mermaid
flowchart TB
    subgraph P1["Part 1 · Data prep"]
        CSV[disney-500.csv] --> DOCS["500 search documents<br/>id, report_date, category, notes, …"]
    end
    subgraph P3["Part 3 · Embeddings"]
        DOCS --> EMB["Azure OpenAI<br/>text-embedding-ada-002<br/>1536 dims"]
    end
    subgraph P2["Part 2 · Index schema"]
        IDX[("Azure AI Search index<br/>inverted index + HNSW vector index")]
    end
    EMB --> IDX
    DOCS --> IDX
    subgraph P4["Part 4 · Three search functions"]
        KW[keyword_search]
        VS[vector_search]
        HY[hybrid_search]
    end
    IDX --> KW & VS & HY
    subgraph P5["Part 5 · Comparison (10 pts)"]
        EV["Hit@1 · Hit@5 · MRR@10<br/>table + chart + analysis"]
    end
    KW & VS & HY --> EV
```

### How each method ranks results

```mermaid
flowchart LR
    Q([query text])
    Q --> T[tokenise + stem] --> BM["BM25 score<br/>term frequency × rarity"] --> L1[keyword ranked list]
    Q --> E[embed query] --> ANN["HNSW nearest neighbours<br/>cosine similarity"] --> L2[vector ranked list]
    L1 --> RRF["RRF: score(d) = Σ 1 / (60 + rank_i(d))"]
    L2 --> RRF
    RRF --> L3[hybrid ranked list]
```

> **Why RRF scores look tiny:** a document ranked #1 in both lists scores 1/61 + 1/61 ≈ 0.033.
> Only the *order* matters; you can't compare RRF scores with BM25 or cosine scores.

---

## 4. Environment

The search index **already exists** and holds all 500 documents with their vectors, so you don't
create or upload anything, and you don't need to sign in to Azure (no `az login`). The notebook reads
every setting from a `.env` file in the lab folder and connects with API keys:

| `.env` variable | Purpose | Example |
|---|---|---|
| `AZURE_SEARCH_ENDPOINT` | Azure AI Search service URL | `https://5350-lab.search.windows.net` |
| `AZURE_SEARCH_API_KEY` | Search API key | *(from your instructor)* |
| `AZURE_SEARCH_INDEX` | Name of the existing index | `disney-lostfound` |
| `AZURE_OPENAI_ENDPOINT` | Azure OpenAI resource URL | `https://5350.openai.azure.com` |
| `AZURE_OPENAI_API_KEY` | Azure OpenAI API key | *(from your instructor)* |
| `AZURE_OPENAI_EMBEDDING_DEPLOYMENT` | Embedding deployment | `text-embedding-ada-002` |

Copy `.env.example` to `.env` and fill it in. The two API keys are required; the other settings fall
back to the class defaults shown above. You still write and validate the schema and generate the
embeddings yourself: Part 2 checks your schema against the existing index's field types.

```mermaid
flowchart LR
    E[".env<br/>endpoints · API keys · index name"] --> C["API-key clients"]
    C --> A["Validate schema locally<br/>Embed 500 docs locally<br/>Query the existing index"]
```

---

## 5. Tasks

```mermaid
flowchart LR
    A["Part 0<br/>Setup<br/>0 pts"] --> B["Part 1<br/>Data prep<br/>2 pts"] --> C["Part 2<br/>Index schema<br/>4 pts"] --> D["Part 3<br/>Embeddings<br/>3 pts"] --> E["Part 4<br/>3 searches<br/>6 pts"] --> F["Part 5<br/>Comparison<br/>10 pts"]
    F -.-> G["Bonus<br/>semantic reranker<br/>+2 pts"]
```

### Part 0 · Setup (0 pts)
Create your `.env` (see section 4), run the install, configuration and client cells, and confirm the access check
shows the embeddings working and 500 documents in the index.

### Part 1 · Data preparation (2 pts)
- Load the CSV with pandas and plot the 15 most common categories.
- Write `to_document(row)` to map one CSV row to a search document with the field names from Part 2.
  `report_date` must be ISO-8601 with a time zone (`2025-07-14T00:00:00Z`) and confidences must be floats.
- Write `embedding_text(doc)` to choose the text you will embed. Justify your choice in one sentence.

### Part 2 · Index schema (4 pts)
Write `build_index()` to return a `SearchIndex` with:

| Field | Type | Required attributes |
|---|---|---|
| `id` | String | **key**, filterable |
| `report_date` | DateTimeOffset | filterable, sortable |
| `location`, `status` | String | filterable, facetable |
| `category` | String | **searchable** (`en.microsoft` analyzer), filterable, facetable |
| `notes` | String | **searchable** (`en.microsoft` analyzer) |
| `predicted_type1`, `predicted_type2` | String | filterable, facetable |
| `predicted_type1_confidence`, `predicted_type2_confidence` | Double | filterable, sortable |
| `notes_vector` | Collection(Single) | 1536 dimensions, HNSW profile, **cosine** metric |

In a markdown cell, explain why the predicted types are filterable but **not** searchable.

### Part 3 · Embeddings (3 pts)
- Write `embed(texts)` to embed a list of strings **in batches** (one API call per batch, not per document).
- Embed all 500 documents and confirm the shape is (500, 1536).
- Run the provided cosine-similarity sanity check and explain the result in one or two sentences.

### Part 4 · Three search functions (6 pts)
Write `keyword_search`, `vector_search` and `hybrid_search`. Each takes `(query, top=10, filter=None)`
and returns a list of result dicts that include `id`, `category`, `notes` and `@search.score`.
Then run the provided demo, including a **filtered** hybrid query (unclaimed items reported in December).

### Part 5 · Comparison of the three methods (10 pts)
1. **Metrics (3 pts).** For every query in `eval_queries.json` and every method, record the rank of the
   first correct result (top 10). Compute **Hit@1**, **Hit@5** and **MRR@10** for each method.
2. **Presentation (2 pts).** Show a per-query rank table and a summary table, plus a grouped bar chart of the three metrics by method.
3. **Your own queries (2 pts).** Write **3 new labelled queries**: one where you expect keyword search
   to win, one for vector search and one for hybrid search. Label their correct `ItemId`s with pandas,
   run them through all three methods, and report whether your prediction held.
4. **Analysis and recommendation (3 pts).** In 250–400 words:
   - Explain at least **three specific queries** where the methods disagree. Name the mechanism in each case
     (BM25 term matching, stemming, embedding similarity, RRF fusion).
   - Recommend a method (or combination) for the Lost & Found desk, backed by your numbers, and name one
     limitation of this evaluation.

### Bonus · Semantic reranker (+2 pts, total capped at 25)
Add `semantic_search` (hybrid + `query_type="semantic"`, configuration `lostfound-semantic`) as a fourth
method in your Part 5 tables and chart, and explain where the reranker helps or hurts.

---

## 6. Grading summary

```mermaid
pie showData
    title 25 points
    "Part 1 · Data prep" : 2
    "Part 2 · Index schema" : 4
    "Part 3 · Embeddings" : 3
    "Part 4 · Search functions" : 6
    "Part 5 · Comparison" : 10
```

The full criteria are in [`rubric.md`](rubric.md). The `assert` self-check cells show whether a part
works, but passing them doesn't guarantee full marks: explanations and analysis are graded by hand.

## 7. Rules

- Individual work. You may use the course notebooks, the Azure documentation and the SDK reference.
- Submit the notebook **with outputs**. Cells that weren't executed get no credit.
- Don't paste API keys into the notebook: keep them in `.env`, which `.gitignore` keeps out of the repo.
