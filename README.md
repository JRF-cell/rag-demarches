# rag-demarches

A question-answering system over the French public-service sheets of Service-Public.fr ("fiches pratiques Particuliers"), built step by step with an evaluation protocol for every component. I want to measure each piece honestly: how much a dense model beats BM25 on this corpus, whether hybrid search helps, and whether fine-tuning an embedding model on the domain is worth it.

Everything runs on free resources: open-source models, a laptop GPU (Apple M2, MPS), and free API tiers for the LLM steps. No RAG framework: the retrieval, evaluation and statistics code is written by hand with pandas, numpy, bm25s and sentence-transformers.

## Where the project stands

| Phase | Status |
|---|---|
| 1. Ingestion of the XML sheets and chunking | done |
| 2. Evaluation set (generated questions, hand review, trap questions) | done |
| 3. Retrieval baselines: BM25, dense, hybrid | done |
| 4. Fine-tuning the embedding model | training pairs being generated |
| 5. Reranker | planned |
| 6. Answer generation and LLM-as-judge evaluation | planned |
| 7. FastAPI service, Docker, CI | planned |

## Results so far

All numbers below come from files under `results/`, written by scripts. `results/retrieval.md` has the full tables.

### Retrieval baselines

Index: 36931 chunks from 2873 sheets. Test questions: 320 validated questions on test sheets. Metrics are on chunks: a hit is any chunk labelled relevant for the question.

| method | R@5 | R@10 | MRR@10 | sheet R@5 | median latency |
|---|---|---|---|---|---|
| BM25 | 0.653 | 0.759 | 0.481 | 0.834 | 0.34 ms |
| BM25 + French stemming | 0.694 | 0.794 | 0.508 | 0.863 | 0.38 ms |
| multilingual-e5-base (dense) | 0.791 | 0.884 | 0.627 | 0.938 | 15.15 ms |
| hybrid (RRF of stemmed BM25 and dense) | 0.794 | 0.878 | 0.608 | 0.928 | 15.66 ms |

On the 80 questions I reviewed by hand, the gap is wider: MRR@10 goes from 0.455 for stemmed BM25 to 0.662 for the dense model.

I compare runs with a paired bootstrap over questions (10000 resamples), because 320 questions leave real uncertainty:

- Dense vs stemmed BM25, MRR@10: +0.119, 95 % interval [+0.073, +0.165] on all questions, and +0.207 [+0.111, +0.305] on the hand-reviewed ones.
- French stemming vs plain BM25, R@5: +0.041 [+0.000, +0.081].
- Hybrid vs dense, MRR@10: -0.019 [-0.054, +0.016] on all questions, and -0.088 [-0.161, -0.017] on the hand-reviewed ones.

The last result went against what I expected. Reciprocal rank fusion with BM25 does not improve on the dense model here, and on the reviewed questions it ranks the right chunk lower. My reading, not yet tested, is that BM25 is weak enough on these questions that giving it equal weight in the fusion pulls good dense rankings down. I keep the hybrid run in the tables as a measured negative result; a weighted fusion is one thing to try in the reranker phase.

Trap questions are reported apart, with very small counts. On the 5 colloquial questions, the dense model reaches R@5 0.600 against 0.200 for stemmed BM25: casual wording is where lexical search breaks down.

### A split without leakage

Many sheets share whole paragraphs (the same rule copied in several sheets). A random split by sheet would leave 609 of 6910 test chunks with an identical twin in the training sheets, so a fine-tuned model could score on text it has already seen. I group sheets that share a chunk of at least 20 words and assign whole groups to train or test, stratified by theme. With this split, 0 of 7277 test chunks have a copy on the train side. A test in `tests/` checks that train and test sheets stay disjoint.

The same method draws a development set of 230 sheets from the 2288 train sheets, so that fine-tuning settings are chosen without touching the test set.

### Evaluation set

- 320 questions written by Gemini Flash-Lite from 108 test sheets, each tied to the chunk that answers it.
- I reviewed a random sample of 80 by hand: 53 accepted as is, 27 edited (answer, wording, or relevant chunks), none rejected (`results/review/review_stats.json`).
- A separate set of trap questions I wrote myself: out-of-corpus questions, vague questions, colloquial phrasing, and false premises. They test refusal and robustness in the generation phase.
- Every metric is reported on three subsets: all validated questions, the hand-reviewed ones, and the trap questions by category, with the count next to each number.

### Fine-tuning (in progress)

Training pairs (question, chunk) come only from train sheets, never from sheets used by a trap question, and never from a chunk whose text also appears on the test side. The plan in `results/pairs/estimate.json` covers 10000 chunks in 1000 API calls. Training will use `CachedMultipleNegativesRankingLoss` on a free Kaggle GPU, with a learning-rate sweep chosen on the dev set, then a single final run on the test set and a bootstrap against the base model.

One caveat I want visible: the training pairs are now written by a Gemini model, like the test questions. My first choice was Gemma 4 to keep the two apart, but its free tier answered mostly HTTP 503 for two days, and other free APIs either required a card or wrote unusable questions. I use an earlier Gemini generation than the one that wrote the test questions, and I will report the possible style bias next to the fine-tuning results (decision D18).

## How it is built

- Ingestion: the XML feed (schema 3.5) is parsed with lxml. One chunk per section, cut at 250 words on line boundaries, each chunk prefixed with `sheet title > section path`. Only 35 of 36931 chunks exceed the 512-token limit of e5.
- Lexical search: bm25s with my own tokenizer (French stop words, Snowball stemming applied before accent removal).
- Dense search: `intfloat/multilingual-e5-base` at a pinned revision, exact dot product in numpy, embeddings cached on disk. Encoding runs at 37.6 chunks per second on the M2 GPU.
- LLM calls: a small client on the standard library with a disk cache (no call is ever paid twice), pacing on requests and tokens per minute, retries on 429/5xx and dropped connections, and automatic resume after outages.
- Every experiment has a YAML config in `configs/` with a fixed seed, and writes its outputs to `results/<experiment>/` with the config copied next to them.

Each design choice is written up in `docs/decisions.md` (context, decision, rejected options, consequences).

## Reproduce

Python 3.11+.

```bash
make install            # virtualenv and dependencies
make data               # download the dated snapshot, parse, chunk
make split              # train/test split by groups of linked sheets
make eval EXP=bm25_stem # one retrieval experiment from configs/bm25_stem.yaml
make report             # bootstrap and results/retrieval.md
make test               # pytest
make lint               # ruff
```

The question and pair generation steps call the Gemini API and need a `GEMINI_API_KEY` in `.env` (free tier). Their responses are cached, so a rerun costs nothing.

## Repository layout

```
src/ingest/      download, XML parsing, chunking, corpus statistics
src/evaluation/  split, question generation, review tool, metrics, bootstrap, report
src/retrieval/   BM25, dense, hybrid, experiment runner
src/training/    dev split, training pair generation
eval/            split, validated questions, trap questions, dev split
configs/         one YAML per experiment
results/         metrics and statistics written by the scripts
docs/            decision log
tests/           pytest suite (parsing on real sheets, chunking, split, metrics, API client)
```

## Data and license

Data: "Fiches pratiques et ressources de Service-Public.gouv.fr Particuliers", by Service-Public.gouv.fr / Direction de l'information légale et administrative (DILA), published on data.gouv.fr under the Licence Ouverte / Open Licence v2.0. Snapshot used: `vosdroits-3.5-20261124.zip`, downloaded on 24 November 2026 from https://lecomarquage.service-public.gouv.fr/vdd/3.5/part/zip/vosdroits-latest.zip (details and checksum in `data/README.md`). Raw data is not versioned.

Code: MIT license.
