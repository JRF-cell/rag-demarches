# Decision log

Each entry follows a short ADR format: context, decision, rejected options, rationale, consequences.

## D1. Corpus scope

- **Date:** 2026-11-24
- **Status:** accepted

**Context.** The 3.5 snapshot of 2026-11-24 contains 2 997 F sheets (`results/corpus_stats_raw.json`). Their types differ a lot in content: 87 "Recherche guidée" sheets hold 121 body words in total, and 83 of them have none; 15 "Fiche avec liens externes" hold 788 words; 22 "Fiche Comment faire si conditionné" hold 185 937 words, have no theme and are life-event guides spanning several procedures. The two main types are "Fiche d'information conditionnée" (1 497 sheets, 3 652 468 words) and "Fiche Question-réponse conditionnée" (1 376 sheets, 1 397 457 words), spread over 11 themes.

**Decision.** Keep every "Fiche d'information conditionnée" and "Fiche Question-réponse conditionnée", across all themes. Drop the other F types, and all N and R files.

**Rejected options.**
- A few themes only: cheaper to encode, but retrieval becomes artificially easy (fewer neighbouring sheets compete), the choice of themes is arbitrary, and every off-topic question would end in a refusal.
- A stratified sample per theme: covers all themes at bounded cost, but leaves holes; a question can target a sheet that is absent, which biases both recall and refusal metrics.

**Rationale.** Retrieval metrics are only meaningful on the real competition between sheets. The dropped types either carry almost no text or are life-event guides without a theme; their overlap with other sheets has not been measured.

**Consequences.**
- Encoding and fine-tuning cost is the highest of the three options; encoding throughput is measured in phase 3, not estimated.
- The parser filters on the `type` attribute of `<Publication>`.
- The scope is fixed before the train/test split and does not change afterwards.

## D2. Chunking strategy

- **Date:** 2026-11-24
- **Status:** accepted

**Context.** The 2 873 in-scope sheets parse into 28 070 sections (`results/section_stats.json`). Section length is very uneven: median 94 words, p90 357, p99 1 134, max 19 066. 4 863 sections exceed 250 words and 1 622 have fewer than 20.

**Decision.** One chunk per section (chapter or sub-chapter, prefixed by its situation when there is one). A section longer than 250 words is cut at line boundaries by greedy packing; a single line longer than 250 words is cut into 250-word slices. No overlap. Every chunk carries a context header `sheet title > section path`, which is part of the indexed text. Short sections are kept as they are.

**Rejected options.**
- Same strategy with a one-line overlap between pieces of a split section: overlap only affects split sections and creates near-duplicates that inflate the number of relevant chunks per question. Left as a variant to measure in the retrieval experiments.
- Fixed 200-word windows with a 150-word stride, ignoring structure: 31 977 chunks but 6 176 294 indexed words instead of 4 721 094, and a window can mix two sections or two situations. Kept only as a possible baseline.
- Other limits: 150 words gives 48 385 chunks; 400 words gives 31 799 chunks with longer inputs for the embedding model.

**Rationale.** A chunk never spans two sections, so a citation points to one section of one sheet, and the ground truth of the evaluation set is defined on stable units.

**Consequences.**
- 36 931 chunks; body length median 109 words, max 250; with header, max 297 words (`results/corpus_stats.json`).
- The token length of chunks must be checked against the input limit of the embedding model chosen in D3.
- Near-identical sections exist across situations of a same sheet (for instance public service branches), so several chunks can be relevant to one question.

## D7. Train/test split

- **Date:** 2026-11-24
- **Status:** accepted, frozen

**Context.** Fine-tuning must never see the text behind a test question. Splitting by sheet is not enough on its own: some chunk bodies appear word for word in several sheets. With a plain random 80/20 split by sheet (seed 42), 609 of the 6 910 test chunks of at least 20 words have a body that also appears in a train sheet (`results/split/split_stats.json`).

**Decision.** Sheets sharing a normalised chunk body of at least 20 words are linked, and each connected group goes entirely to train or to test. Groups are assigned to test theme by theme (majority theme of the group) until each theme reaches 20 % of its sheets. Seed 42. The result is written once to `eval/split.json`; the script refuses to overwrite it with a different split.

**Rejected options.**
- Random 80/20 by sheet: simplest, but leaks shared text into train, as measured above.
- Group split at 90/10: more training sheets, but about one candidate question per test sheet, so less diversity in the evaluation set.

**Rationale.** Groups are small (2 485 groups, 2 307 single sheets, largest 25 sheets), so keeping them whole costs little balance. Theme stratification keeps every theme in the test set.

**Consequences.**
- 585 test sheets (7 645 chunks) and 2 288 train sheets (29 286 chunks). No test chunk of at least 20 words shares its body with train; 19 shorter test chunks do.
- Because groups are assigned whole, a theme can exceed 20 %: "Étranger - Europe" has 41 test sheets out of 166.
- The retrieval index stays the full corpus. The split only decides where evaluation questions come from and which sheets fine-tuning may use.
- PyTest checks that train and test are disjoint, cover the corpus, and share no long chunk body.

## D8. Relevance unit for retrieval metrics

- **Date:** 2026-11-24
- **Status:** accepted

**Context.** A question is generated from one chunk, but the same text can appear in other chunks: across situations of one sheet (for instance the FPE, FPT and FPH branches of F1690) or across sheets.

**Decision.** Relevance is defined on chunks. The relevant set of a question is its source chunk plus every chunk of the corpus with the same normalised body. It is stored with the question and can be narrowed by hand during review when the question names a specific situation. Sheet-level Recall and MRR are computed from the same labels and reported as secondary metrics.

**Rejected options.**
- Sheet level only: a sheet holds a median of 9 chunks, so finding the right sheet does not mean finding the passage that answers.
- Source chunk only: penalises a system that returns an identical copy of the right text.

**Consequences.**
- Recall@k counts a hit when any relevant chunk is in the top k; MRR uses the rank of the first relevant chunk.
- The share of questions with more than one relevant chunk is reported with the candidate set.

## D9. LLM for candidate questions

- **Date:** 2026-11-24
- **Status:** accepted

**Context.** Candidate questions are generated on test sheets only, within a zero budget.

**Decision.** Gemini Flash-Lite through the Google AI Studio free tier, called with the standard library (`urllib`). One call per sampled test sheet: it receives up to 5 chunks with their ids and returns 3 questions, each tied to one chunk. Responses are cached on disk by prompt hash, calls are paced to the rate limit, and HTTP 429 triggers a backoff. Gemini Flash is a fallback for sheets whose questions are poor.

**Rejected options.**
- Gemini Flash for everything: better French, but a much lower free daily cap, so the run would take several days.
- Qwen on a Kaggle GPU: no request cap, but weaker at rephrasing and from the same family as the answer generator.

**Consequences.**
- The judge (D4) is also a Gemini model. It grades answers produced by Qwen, not its own answers, but question style may favour it; this is listed as a limitation.
- The free tier may use prompts for training; the corpus is public under the Licence Ouverte.

## D10. Config format

- **Date:** 2026-11-24
- **Status:** accepted

**Decision.** YAML configs read with `yaml.safe_load` (PyYAML). Each experiment copies its config into `results/<name>/`.

**Rejected options.** TOML with the standard `tomllib` (no dependency, but a different format from the rest of the plan); JSON (no comments).

## D11. Conditional content

- **Date:** 2026-11-24
- **Status:** accepted

**Context.** A `<Condition>` holds no text: it references questionnaire variables (`<estVrai var="T..."/>`), whose labels only exist in the `<Questionnaire>` of 107 of the 2 873 sheets. The parser skips both, so a conditioned element keeps its text but loses the condition under which it applies (`results/condition_stats.json`). No body text is lost: 0 missing words in conditioned sections, apart from 67 words of links and online services that sit in skipped blocks. 2 576 conditions sit on titled elements (`Cas`, `Situation`, `Chapitre`, `SousChapitre`), whose title is kept and states the case. 282 sit on untitled elements (`FragmentConditionne`, `Introduction`, `Item`); their text appears in 266 chunks of 133 sheets. Only 35 of these chunks have a condition whose label exists anywhere in the snapshot, and 160 depend only on variables that are never negated nor assigned by any questionnaire (mostly `T10010`).

**Decision.** Chunking is unchanged. The 266 chunks are listed in `eval/excluded_source_chunks.json`; they stay in the retrieval index but are never used as the source of an evaluation question.

**Rejected options.**
- Prefix lines with the questionnaire label ("question? choice") where it exists: changes 35 chunks only, with labels that are often bare "Oui"/"Non", and requires rebuilding the chunks and the frozen split.
- A generic prefix such as "(selon votre situation)" on all 266 chunks: adds words with no information for BM25 and the embedding model, also requires rebuilding the split.

**Consequences.**
- The split of D7 is untouched.
- 51 of the excluded chunks belong to test sheets (`results/questions/estimate.json`).
- A retrieved chunk can still carry a condition-dependent statement without its condition; this is listed as a limitation of the answers.

## D12. Hand-written trap questions

- **Date:** 2026-11-25
- **Status:** accepted

**Context.** Generated questions are all answerable, written from one chunk and phrased cleanly. They do not test what a real user also sends: questions outside the corpus, vague questions, colloquial wording, and questions built on a false premise. Trap questions were written by hand for these four cases. The sheets that answer the colloquial and false-premise questions are mostly train sheets (field `target_split`), because the topics were chosen for being common, not by split. Phase 4 generates fine-tuning pairs from train sheets, so a fine-tuned model could have seen pairs about the very sheets these questions target.

**Decision.**
- Trap questions live in `eval/questions_pieges.jsonl`, apart from the generated set. Each line has a `category`, an `expected_behavior`, the relevant chunks (empty for out-of-corpus and vague questions, extended to identical chunks as in D8), the target sheets, and a `correction` for false premises.
- Their results are reported separately from the generated set.
- Fine-tuning pairs are never generated from the target sheets of a trap question. The split of D7 is unchanged: these sheets stay train sheets and stay in the retrieval index.

**Rejected options.**
- Keep the trap questions with no exclusion: base and fine-tuned models could only be compared on the few questions whose target is a test sheet.
- Rewrite the questions so that they target test sheets: removes the leak but moves away from the most common real requests.
- Merge them into the generated set: their expected behaviour differs, half of them have no relevant chunk, and the metrics of the generated set would no longer be comparable across runs.

**Consequences.**
- A few train sheets give no fine-tuning pair.
- The relevant chunks of trap questions are chosen by hand and validated at the same time as the questions.

## D13. Evaluation subsets

- **Date:** 2026-11-25
- **Status:** accepted

**Context.** `eval/questions_validees.jsonl` mixes questions reviewed by hand (`accepted`, `edited`) with questions accepted without review (`auto_accepted`), whose quality is only estimated from the rejection rate of the sample. The trap questions of D12 test other behaviours and are few per category.

**Decision.** From phase 3 on, every metric is reported on three subsets:
- all validated questions;
- the questions reviewed by hand (`accepted` + `edited`);
- the trap questions, per category.

Retrieval metrics on trap questions apply to the categories that have relevant chunks (`colloquial`, `false_premise`); out-of-corpus and vague questions are scored on refusal in phase 6. Each table gives the number of questions of each subset next to the metric.

**Rejected options.**
- All questions only: hides whether unreviewed questions behave differently from reviewed ones.
- Reviewed questions only: discards most of the set and widens the confidence interval.

**Consequences.**
- A gap between "all" and "reviewed" is a signal on the quality of auto-accepted questions, not on the system.
- With few trap questions per category, a single question moves the rate by a large step, so counts are shown next to rates.

## D3. Base embedding model

- **Date:** 2026-11-25
- **Status:** accepted (the reranker is chosen in phase 5)

**Context.** The dense baseline must read French, take chunks of up to 297 words (`results/corpus_stats.json`), run on a laptop CPU or a free Kaggle GPU, and be small enough to be fine-tuned for free in phase 4.

**Decision.** `intfloat/multilingual-e5-base`, pinned to revision `d128750597153bb5987e10b1c3493a34e5a4502a` (MIT licence, 278M parameters, 768 dimensions, 512 input tokens, from its model card and config). Queries are prefixed with `query: ` and chunks with `passage: `, as the model expects. Vectors are L2-normalised.

**Rejected options.**
- `BAAI/bge-m3`: longer input and probably stronger, but about twice the size, which makes encoding and free fine-tuning slower.
- `paraphrase-multilingual-MiniLM-L12-v2`: fast, but its default input length is far below the length of our longest chunks, so many chunks would be truncated.

**Consequences.**
- The share of chunks longer than 512 tokens is measured with the model's tokenizer before encoding (`results/token_lengths/`).
- Phase 4 fine-tunes this same model, so base and fine-tuned results are directly comparable.

## D14. Lexical, dense and hybrid baselines

- **Date:** 2026-11-25
- **Status:** accepted

**Context.** There is no development set: any parameter tuned by looking at test scores would leak the test set into the method.

**Decision.**
- BM25 with `bm25s` and default parameters, on the indexed text of D2 (header and body). Tokenizer written by hand: lower case, accents removed, French stop words removed. Two variants, reported separately: without stemming, and with the French Snowball stemmer from `PyStemmer`.
- Dense search: exact dot product over normalised vectors with numpy. The corpus fits in memory, so an approximate index would only add error.
- Hybrid: reciprocal rank fusion with k = 60, fixed in advance, over the top 100 results of each list.
- Encoding throughput is measured locally on a sample first; the full corpus moves to a free Kaggle GPU only if the local run is too slow. Vectors are cached under `data/`, not versioned.

**Rejected options.**
- No stemming only: French inflection penalises BM25, which would make the dense model look better than it is.
- Weighted sum of normalised scores for the hybrid: the weight would have to be tuned, and the only labelled set is the test set.
- faiss: unnecessary at this size, and an approximate index would mix search error with model error.

**Consequences.**
- The lexical baseline reported against the dense model is the better of the two BM25 variants, and both are published.
- Phase 4 uses a development set drawn from train sheets for every tuned hyperparameter.

## D15. Uncertainty on differences between runs

- **Date:** 2026-11-25
- **Status:** accepted

**Context.** Some gaps between methods amount to one or two questions out of 320, and the reviewed subset has 80 questions. A table of means alone cannot tell a real gap from noise.

**Decision.** Every comparison of two runs is reported with a paired bootstrap over questions: 10 000 resamples, seed 42, 95 % percentile interval on the mean difference, the share of resamples where the second run does not beat the first, and the count of questions won by each run (`configs/bootstrap.yaml`, `results/bootstrap/comparisons.json`). It covers the "all" and "reviewed" subsets of D13; trap subsets are commented question by question instead, as an interval over a handful of questions carries no information.

**Rejected options.**
- Unpaired intervals on each run: ignore that both runs answer the same questions, so they are much wider than needed.
- A McNemar test on Recall@k only: fits binary metrics but not MRR.

**Consequences.**
- No interval is corrected for multiple comparisons; the report lists every comparison made, so the reader sees how many there are.
- The same procedure compares the base and fine-tuned models in phase 4.

## D16. Fine-tuning pairs

- **Date:** 2026-11-25
- **Status:** accepted; generator and prompt superseded by D18

**Context.** Fine-tuning needs (question, chunk) pairs drawn from train sheets only. After removing the target sheets of trap questions (D12), conditional chunks (D11), chunks under 40 words, chunks whose text also appears in a test sheet, and duplicate texts, 20 451 chunks of 2 254 train sheets remain. The free tier of `gemma-4-31b-it` allows 30 requests and 16 000 tokens per minute and 14 400 requests per day; tokens per minute is the binding limit.

**Decision.**
- 10 000 eligible chunks, drawn with seed 42 so that every eligible sheet has at least one chunk, the rest drawn at random.
- One question per chunk, written by `gemma-4-31b-it`, up to five chunks of the same sheet per call. Gemma belongs to a different family from the model that wrote the test questions (D9), so the fine-tuned model cannot learn the style of the test questions.
- A question is dropped when at least 70 % of its content words appear in its chunk (same measure as D9), and duplicate questions are dropped.
- Calls are paced on tokens per minute as well as requests per minute, cached on disk and resumable. The number of calls and tokens is estimated with the real prompts and approved before the run.
- Thinking is turned off (`thinking_level: minimal`). By default the model writes a reasoning part before its answer; those tokens count toward the per-minute limit and lengthen the run accordingly. A probe on the same prompt with thinking off returned an empty reasoning part and no thinking tokens; the resulting estimate is in `results/pairs/estimate.json`.

**Rejected options.**
- Every eligible chunk: about twice the generation time for a first run; the cache allows extending the set later without paying twice.
- 5 000 chunks: thinner coverage of the sheets.
- Keeping thinking on: on the probe it phrased the questions slightly further from the text, but writing one question per extract needs little reasoning, and the overlap filter already drops questions too close to their chunk.

**Consequences.**
- A random sample of generated pairs is read by hand before training.
- Pairs are versioned (`data/pairs/`) so that training can be reproduced without calling the API.

## D18. Pair generator: Gemini 3.1 Flash-Lite

- **Date:** 2026-11-29
- **Status:** accepted; supersedes the generator and prompt of D16

**Context.** On the free tier, `gemma-4-31b-it` answered mostly HTTP 503 ("high demand") over two days, and a probe of `gemma-4-26b-a4b-it` also hit it. Other free APIs were tried: Mistral now requires a payment method for API access on its free plan, and the models reachable on NVIDIA NIM were either too slow, unavailable for the account, or wrote questions that do not name the procedure. Among the Gemini models of the free tier (limits in `configs/pairs.yaml`), only the Flash-Lite models allow enough requests per day, and `gemini-3.5-flash-lite` wrote the test questions (D9).

**Decision.**
- `gemini-3.1-flash-lite` writes the pairs, with thinking set to minimal. It is an earlier generation than the model of the test questions, but of the same family.
- Ten chunks per call, taken in sheet then document order, so that one call can span several sheets (prompt v2: each excerpt carries the title of its sheet). The daily request cap is the binding limit, and one sheet per call cannot go below one call per sheet.
- The rest of D16 is unchanged: same 10 000 chunks, overlap and duplicate filters, cache, pacing and dev sheets. Runs stop below the daily cap and resume the next day from the cache.

**Rejected options.**
- Waiting for Gemma 4: no way to know when the service would answer again.
- Gemini Flash models other than Flash-Lite: too few requests per day on the free tier.
- `gemini-3.5-flash-lite`: the very model of the test questions.
- Five or ten chunks of a single sheet per call: about two to three times more calls, so days more of quota (`results/pairs/estimate.json` gives the planned calls).

**Consequences.**
- Training questions and test questions now come from the same model family. The fine-tuned model may learn how Gemini phrases questions, so a gain measured on Gemini-written test questions may be partly a style effect. The questions written by hand (colloquial and false-premise traps, D12) are not affected, but too few to measure that effect; this limit is stated next to the fine-tuning results.
- A probe call checks that questions name their procedure and do not mix sheets before the full run.

## D17. Development set for fine-tuning

- **Date:** 2026-11-25
- **Status:** accepted

**Context.** Hyperparameters and checkpoints must be chosen without the test set.

**Decision.** 10 % of the train sheets form a development set, drawn by groups of linked sheets and stratified by theme with the method of D7, seed 42, frozen in `eval/dev_split.json`. Pairs of dev sheets are never trained on. Dev metrics are computed on an index of train and dev chunks only, so test chunks are never encoded before the final evaluation. A test checks that train, dev and test sheets are disjoint.

**Rejected options.**
- Holding out random pairs: two questions on the same sheet, or on two sheets sharing a text, could fall on both sides.

**Consequences.**
- Dev questions are written by the same model as the training pairs, so the dev gain likely overestimates the test gain; dev only ranks settings against each other.

## D6. Fine-tuning hyperparameters

- **Date:** 2026-11-25
- **Status:** accepted

**Decision.**
- Loss: `CachedMultipleNegativesRankingLoss` (in-batch negatives), effective batch 128 computed in mini-batches of 32.
- Same prefixes as the base model (`query: `, `passage: `), 512 input tokens, fp16, 10 % linear warmup, at most 3 epochs, seed 42.
- Dev evaluation twice per epoch; the checkpoint with the best dev MRR@10 is kept.
- Search on dev in four runs: learning rate 1e-5, 2e-5 and 5e-5 without hard negatives, then the best rate with one BM25 hard negative per pair. A hard negative is the best BM25 (with stemming) result among train chunks that is not from the same sheet, not from a linked sheet and not an identical text.

**Rejected options.**
- Plain `MultipleNegativesRankingLoss`: memory caps the batch near 32, so each question sees fewer negatives.
- A wider grid: more GPU time for settings that dev cannot rank reliably.

## D5. Where fine-tuning runs

- **Date:** 2026-11-25
- **Status:** accepted

**Decision.** Training runs on a free Kaggle GPU notebook; inputs are uploaded as a Kaggle dataset, the trained model is downloaded and never versioned, and training logs are copied to `results/`. The final test evaluation runs locally with the same script and device as the baseline (`src/retrieval/run.py`, MPS), so latencies stay comparable.

**Rejected options.**
- Free Colab: no guaranteed GPU and sessions that disconnect.
- Final evaluation on Kaggle: faster encoding, but latencies would not be comparable with the baseline.
