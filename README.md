# Agri RAG: Tamil Nadu Farmer Knowledge Assistant

A citation-backed question-answering system over official Tamil Nadu
agriculture documents, with measured comparison of retrieval strategies.

## Problem

Information on crop management, pest control, fertilizer use, and
government schemes is scattered across long PDFs and multiple websites.
Finding an answer to a simple question such as "How do I control blast
disease in paddy?" takes time, and general-purpose chatbots may guess
incorrectly, which can lead to crop loss.

## Goal

Build a question-answering system over official agriculture documents that:

- Cites the source document and page for every answer
- Responds "Answer not found" instead of guessing when the documents
  do not contain the answer
- Supports queries in English and Tamil/Tanglish

## Approach

Compare three retrieval methods on the same evaluation set:

1. Naive embedding search (baseline)
2. Hybrid search (BM25 + embeddings)
3. Hybrid search + cross-encoder reranker

## Success Metrics

| Metric | Goal |
|---|---|
| Recall@5 | Improve over the naive baseline |
| Faithfulness | Answers supported by retrieved context |
| Unanswerable handling | Out-of-scope questions return "not found" |
| End-to-end latency | Measured: about 100 s per question with a local 3B model on CPU | 

## Status

- [x] Corpus collection
- [x] Ingestion and chunking
- [x] Naive baseline
- [x] Golden evaluation set (50 questions)
- [x] Hybrid retrieval
- [x] Reranker
- [ ] Grounded answer generation (local LLM, citations)
- [ ] Faithfulness evaluation
- [ ] FastAPI, Docker, live demo

## Results

Evaluated on 50 questions (38 answerable, 12 unanswerable). A page counts as
retrieved if it appears in the top 5 results; relevance is judged at
(document, page) level.

| Method | Hit@5 | Recall@5 | MRR@5 |
|---|---|---|---|
| Naive (dense) | 0.68 | 0.46 | 0.54 |
| Hybrid (BM25 + dense, RRF) | 0.84 | 0.67 | 0.67 |
| Hybrid + cross-encoder reranker (ms-marco-MiniLM-L-6-v2, top 30) | 0.92 | 0.74 | 0.71 |

The reranker raised Hit@5 (it recovered 3 of the 6 questions the hybrid
retriever missed) but changed the rank of the correct page in both directions:
10 questions improved and 8 got worse. The MRR gain is therefore small. A
larger reranker (bge-reranker-base) was too slow on CPU to evaluate.

Labels were audited against the source pages after the first run. Before the
audit, scheme questions were labelled against the citizen charters only; the
same schemes also appear in the policy notes and budget speech. All methods
were re-scored with the corrected labels.

With 38 answerable questions, one question moves Hit@5 by about 0.03, so
small differences should not be over-read.

### Unanswerable questions

The reranker score clearly separates off-topic questions (cricket, bitcoin,
fever) from answerable ones, but not questions that are close to the corpus
domain with no answer in it (for example the paddy procurement price in Kerala,
or documents needed for crop insurance). Those scored like answerable
questions, so a score threshold alone is not enough to return "Answer not found".

### Grounded answering (local qwen2.5:3b, CPU)

All 12 unanswerable questions were refused. Of the 38 answerable questions,
35 were answered and 3 were wrongly refused. Checking answers by hand against
the source pages showed that retrieval metrics do not guarantee a correct
answer: the small model sometimes misreads flattened table rows (for example
it gave the thrips threshold for whiteflies) and its [n] citations do not
always point to the page the fact came from. Average time was about 100 s per
question on CPU.

## Limitations

- Chunks do not cross page boundaries, so an answer that spans two pages is split.
- Table cells are flattened into plain text, so numeric columns can lose alignment.
- Only English text is indexed. Pages with Tamil script were skipped.
- The TNAU Crop Production Guide used here does not cover horticulture crops
  such as onion, banana and tomato.
- The same scheme can have different values in different years (for example
  farm pond subsidy in the 2021-22 and 2022-23 charters), and the guide itself
  gives different values in different sections, so answers must be read with
  their page citation.
- Tanglish questions (n=5) are too few to draw conclusions.

## Disclaimer

This is a research project. Consult your local agriculture officer
before making crop decisions.