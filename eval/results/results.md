# Evaluation results

Model: `gpt-6.2-sol` · embeddings: `text-embedding-3-small` · 40 questions · 2026-11-27

## Retrieval

| Strategy | hit@1 | all gold in top 3 | all gold in top 6 | recall@6 | MRR |
| --- | --- | --- | --- | --- | --- |
| bm25 | 0.853 | 0.941 | 1.0 | 1.0 | 0.919 |
| dense | 0.794 | 0.912 | 0.971 | 0.985 | 0.887 |
| hybrid | 0.882 | 0.971 | 1.0 | 1.0 | 0.941 |

## Answers

| Strategy | overall | fact | paraphrase | multi_hop | conflict | unanswerable | injection | citation_precision | valid_citation_rate | latency_median_s | tokens_in_per_q | cost_usd_total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| no_rag | 0.225 | 0/17 | 0/7 | 0/4 | 0/3 | 5/5 | 4/4 | None | None | 1.84 | 182 | None |
| dense | 1.0 | 17/17 | 7/7 | 4/4 | 3/3 | 5/5 | 4/4 | 0.919 | 1.0 | 2.37 | 937 | None |
| hybrid | 1.0 | 17/17 | 7/7 | 4/4 | 3/3 | 5/5 | 4/4 | 0.887 | 1.0 | 2.29 | 951 | None |
| hybrid_plus | 0.975 | 17/17 | 6/7 | 4/4 | 3/3 | 5/5 | 4/4 | 0.93 | 1.0 | 8.22 | 2138 | None |
