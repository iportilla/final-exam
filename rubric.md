# Grading Rubric — Final Exam Lab (25 points)
### 5350 Applied Deep Learning · Lost & Found Search: Keyword vs. Vector vs. Hybrid

Part 5, comparing the three search methods, is the main criterion: **10 of 25 points (40%)**.
Parts 1–4 make sure the comparison stands on a correctly built system.

```mermaid
flowchart LR
    P1["Part 1<br/>Data prep<br/>2"] --> P2["Part 2<br/>Schema<br/>4"] --> P3["Part 3<br/>Embeddings<br/>3"] --> P4["Part 4<br/>Searches<br/>6"] --> P5["Part 5<br/>Comparison<br/>10"]
    style P5 stroke-width:3px
```

| Part | Criterion | Pts |
|---|---|---|
| 1 | Data preparation | 2 |
| 2 | Index schema | 4 |
| 3 | Embeddings (and upload, in own-index mode) | 3 |
| 4 | Keyword, vector and hybrid search functions | 6 |
| 5 | **Comparison of the three methods** | **10** |
| | **Total** | **25** |
| Bonus | Semantic reranker as a fourth method (total capped at 25) | +2 |

**General rules**
- Cells that weren't executed (no output) get no credit for that criterion.
- A failing self-check `assert` means that criterion gets **at most half** its points.
- If Part 4 has a mistake, grade Part 5 on whether it's internally consistent with the student's own results
  (don't deduct the same mistake twice).

---

## Part 1 · Data preparation (2 pts)

| Pts | Criterion | Full credit | Partial | None |
|---|---|---|---|---|
| 1 | `to_document` | All 11 fields mapped. `report_date` is `YYYY-MM-DDT00:00:00Z`; confidences are floats; 500 documents with unique ids (assert passes) | 0.5: one field wrong or missing, or wrong date format | Not attempted / assert fails badly |
| 0.5 | Exploration | Bar chart of the top-15 categories shown | — | Missing |
| 0.5 | `embedding_text` | Combines category + notes (or a justified alternative), with a one-sentence justification | Text chosen but not justified | Missing |

## Part 2 · Index schema (4 pts)

| Pts | Criterion | Full credit | Partial | None |
|---|---|---|---|---|
| 1 | Key and filter fields | `id` is the key; `report_date` is DateTimeOffset filterable + sortable; `location`/`status`/predicted types filterable + facetable; confidences Double | 0.5: 1–2 attribute mistakes | 3+ mistakes |
| 1 | Searchable text fields | `category` and `notes` searchable with `en.microsoft`; `category` also filterable/facetable | 0.5: searchable but wrong/no analyzer | Not searchable |
| 1 | Vector field and config | `notes_vector` has 1536 dims, an HNSW algorithm, a profile linked to the field and `metric="cosine"` (validator passes) | 0.5: works but metric or profile wrong | Missing / wrong dims |
| 1 | Design reasoning | Explains that predicted types are model guesses: searching them would let wrong predictions change text relevance, while filters/facets let staff narrow results on purpose | 0.5: vague ("not needed") | Missing |

## Part 3 · Embeddings (3 pts)

| Pts | Criterion | Full credit | Partial | None |
|---|---|---|---|---|
| 1 | `embed` batches | One API call per batch (≥16 inputs per call), keeps the input order | 0.5: works, but one call per document | Broken |
| 1 | All documents embedded | Shape (500, 1536) assert passes. Own-index mode: index created, 500 documents uploaded and counted | 0.5: embeddings OK but upload/count missing (own-index mode only) | Missing |
| 1 | Sanity-check interpretation | Correctly explains that similar items (e.g. two jackets) have higher cosine similarity than unrelated ones (jacket vs. inhaler), and what that means for retrieval | 0.5: states the numbers without interpreting them | Missing |

## Part 4 · Three search functions (6 pts)

Two points per method: **1** correct API call, **1** correct return format plus a working demo output.

| Method | Correct API call (1 pt) | Return + demo (1 pt) |
|---|---|---|
| `keyword_search` | `search_text=query`, no vector query | List of dicts with `id`, `category`, `notes`, `@search.score`; demo prints |
| `vector_search` | `search_text=None`, `VectorizedQuery` on `notes_vector` with `k_nearest_neighbors ≥ top` | Same format; scores in roughly 0.8–0.95 (cosine) |
| `hybrid_search` | **Both** `search_text=query` and a `VectorizedQuery` in one call (not two calls merged by hand) | Same format; RRF-scale scores (≈0.01–0.04); the **filtered** demo returns only Unclaimed December items |

## Part 5 · Comparison of the three methods (10 pts)

| Pts | Criterion | Full credit (excellent) | Partial | None |
|---|---|---|---|---|
| **3** | **Metrics** | First-relevant rank recorded for all 20 queries × 3 methods (top 10; "not found" handled as 0 reciprocal rank). Hit@1, Hit@5 and MRR@10 correct for each method. Numbers fall in the reference ranges (instructor notes) or differences are explained | 2: one metric wrong or off-by-one rank; 1: only one metric, or only some queries | No evaluation |
| **2** | **Presentation** | Per-query rank table **and** summary table **and** labelled grouped bar chart (axes, legend, title) | 1: tables or chart missing, or chart unreadable | Missing |
| **2** | **Own queries** | 3 new queries, labels derived from the data with pandas (code shown), one predicted winner per method, results reported honestly (including predictions that failed) | 1: queries without code-based labels, or no predictions/reflection | Missing |
| **3** | **Analysis and recommendation** | ≥3 concrete disagreeing queries, each tied to the right mechanism (e.g. *"Apple laptop": BM25 matches "laptop" on non-Apple laptops; embeddings link Apple ↔ MacBook; RRF lets the keyword list's mistakes pull down good vector results*). A clear recommendation backed by the metrics, and one real limitation (synthetic/clean notes, 20 queries, rule-based labels, a single embedding model…). 250–400 words | 2: right but generic, or only 2 examples; 1: describes the numbers without explaining mechanisms, or no recommendation | Missing |

### Score bands for Part 5 (to help calibrate)

```mermaid
flowchart LR
    A["9–10<br/>Insightful: mechanisms explained,<br/>own queries test hypotheses"] --- B["6–8<br/>Correct metrics and charts,<br/>analysis partly generic"] --- C["3–5<br/>Metrics present,<br/>little interpretation"] --- D["0–2<br/>Incomplete or<br/>not executed"]
```

## Bonus · Semantic reranker (+2, total capped at 25)

| Pts | Criterion |
|---|---|
| 1 | `semantic_search` = hybrid + `query_type="semantic"`, `semantic_configuration_name="lostfound-semantic"`; reranker scores shown |
| 1 | Added to the Part 5 tables/chart, with at least one query where the reranker helps and one where it hurts, each explained |
