# Vector retrieval baseline for the movie corpus

## Objective

Establish what conventional vector retrieval can recover from the movie corpus and where it falls short. The baseline informs whether adding Neo4j as a second retrieval path would solve a measured problem.

## Methodology

The corpus contains cleaned Wikipedia articles for 100 films from the 1970s. [Ingestion](../../src/movies/dataset_pipeline/ingestion.py) splits each paragraph independently with LangChain’s recursive text splitter, using up to 180 tokens per chunk and 30 tokens of overlap. The chunk size can shrink to fit the encoder’s input limit after reserving space for movie title, year, section, and subsection. Sentence Transformers’ `all-MiniLM-L6-v2` embeds the enriched chunks and the search queries as normalized 384-dimensional vectors.

[pgvector retrieval](../../src/movies/retrieval/pgvector_search.py) stores those vectors in PostgreSQL and orders chunks by cosine distance, breaking ties by primary key. The schema declares no approximate vector index. The default distance predicate is strictly below 0.5. Each evaluation submits the original question once, with no movie filter, query rewrite, or agent retries. The original semantic run requests up to 10 chunks. Each extended run requests up to 50 and scores prefixes of that single ranked list.

The benchmark contains 40 questions, evenly split between the [standard suite](../../src/movies/evaluations/standard_retrieval_cases.py) and the [entity suite](../../src/movies/evaluations/entity_retrieval_cases.py). The entity suite has five questions each on simple relationships, exhaustive lists, cross-movie relationships, and multi-hop relationships. The reference facts describe expected evidence independently of backend, chunk boundaries, and source wording. Exhaustive cases require all labeled facts. Open-ended cases can specify a smaller number of distinct valid facts from a verified pool.

The [LLM judge](../../src/movies/evaluations/retrieval_judge.py) makes one structured call per question and configuration. It labels each passage for **relevance**, meaning that the passage materially helps answer the question, and separately for **factual support**, meaning it establishes a reference fact. It can also identify facts supported jointly by multiple passages. The prompt requires the judge to use the supplied evidence and distinguish actual credits from things like incidental mentions and credits for a sequel.

Both archived K50 reports identify the judge as `gpt-6-luna`, prompt version `1`, and methodology `semantic-facts-v1`. The [initial calibration set](../../src/movies/evaluations/judge_validation.py) has six hand-labeled examples covering paraphrase, relevant but insufficient evidence, wrong-film credit, partial exhaustive results, duplicates, and a missing multi-hop link. The initial validation output available for review reported a JSON serialization error after receiving the judgments. The serialization fix passed a mocked regression test. A subsequent live agreement score was not available, so no calibration pass rate is reported.

| Metric | Definition |
|---|---|
| Precision@K | Relevant passages divided by passages actually returned within the first K ranks. An empty result scores zero. |
| Fact Recall@K | Distinct required facts supported within the first K ranks divided by the required fact count, capped at 1 for cases that accept any N valid facts. Duplicate evidence adds no coverage. Joint support counts only when every required passage is within the cutoff. |
| Hit Rate@5 | Share of questions with at least one relevant passage in the first five ranks. |
| MRR@10 | Mean reciprocal rank of the first relevant passage, with zero for questions that have no relevant passage in the first ten. |
| nDCG@10 | Binary relevance discounted by `1/log₂(rank + 1)`, divided by the gain for putting the same number of relevant top-ten passages first. This implementation measures order within the retrieved top ten. |
| Complete coverage@K | Count of questions whose retrieved evidence supports the entire required fact target within K. |
| PASS | A relevant passage at rank 5 or earlier **and** complete fact coverage at rank 10 or earlier. |

Metrics are averaged per question over successful judgments. Complete coverage can occur without a PASS if the first relevant evidence arrives after rank 5.

## Original semantic baseline

The original pgvector figures below were supplied with the experiment brief. The original semantic run report was unavailable for checking its per-question judgments or deriving its complete-coverage and PASS counts.

| Metric | Standard | Entity |
|---|---:|---:|
| Hit Rate@5 | 90.00% | 80.00% |
| Precision@5 | 50.08% | 38.25% |
| Precision@10 | 41.08% | 29.58% |
| Fact Recall@5 | 80.83% | 55.00% |
| Fact Recall@10 | 83.33% | 63.75% |
| MRR@10 | 88.00% | 69.25% |
| nDCG@10 | 82.51% | 70.76% |

## Extended retrieval experiments

Results come from `retrieval-k50-pgvector.json` and `retrieval-k50-pgvector-no-threshold.json` in Git commit `cf842c66cf9cc3bf07ec529a1567c4bacaa2fd36`. Both reports can be inspected with `git show cf842c6:<filename>` when that commit is available locally. The first report covers both suites at distance < 0.5. The second covers only the entity suite and omits the distance predicate. Each suite and configuration had 20 scored questions and zero execution errors.

| Cutoff | Standard · < 0.5 Precision / Recall | Entity · < 0.5 Precision / Recall | Entity · no threshold Precision / Recall |
| --- | ---: | ---: | ---: |
| 5 | 49.33% / 80.83% | 38.25% / 53.75% | 37.00% / 56.00% |
| 10 | 38.33% / 83.33% | 27.97% / 61.25% | 27.00% / 65.75% |
| 20 | 30.87% / 87.50% | 23.54% / 68.75% | 20.00% / 73.25% |
| 30 | 27.26% / 87.50% | 20.39% / 68.75% | 15.67% / 75.75% |
| 50 | 25.77% / 87.50% | 17.69% / 73.75% | 12.40% / 85.75% |

### Entity fact recall by category

| Category | Distance filter | @5 | @10 | @20 | @30 | @50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Simple relationships | < 0.5 | 80.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| Simple relationships | Disabled | 80.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| Exhaustive lists | < 0.5 | 5.00% | 5.00% | 5.00% | 5.00% | 5.00% |
| Exhaustive lists | Disabled | 14.00% | 23.00% | 23.00% | 23.00% | 43.00% |
| Cross-movie relationships | < 0.5 | 80.00% | 80.00% | 90.00% | 90.00% | 90.00% |
| Cross-movie relationships | Disabled | 80.00% | 80.00% | 90.00% | 100.00% | 100.00% |
| Multi-hop relationships | < 0.5 | 50.00% | 60.00% | 80.00% | 80.00% | 100.00% |
| Multi-hop relationships | Disabled | 50.00% | 60.00% | 80.00% | 80.00% | 100.00% |

### Complete coverage and PASS

| Configuration | Complete @5 | Complete @10 | Complete @20 | Complete @30 | Complete @50 | PASS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard · < 0.5 | 15/20 | 16/20 | 17/20 | 17/20 | 17/20 | 16/20 |
| Entity · < 0.5 | 8/20 | 9/20 | 12/20 | 12/20 | 14/20 | 9/20 |
| Entity · no threshold | 8/20 | 9/20 | 12/20 | 13/20 | 16/20 | 8/20 |

### Passage count and judge costs

| Configuration | Mean passages | Input tokens | Output tokens | Total tokens | Mean tokens/query | Mean judge time | Total judge time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard · < 0.5 | 28.8 | 98,385 | 24,291 | 122,676 | 6,133.80 | 5.91 s | 118.20 s |
| Entity · < 0.5 | 29.6 | 90,190 | 26,180 | 116,370 | 5,818.50 | 6.37 s | 127.49 s |
| Entity · no threshold | 50.0 | 132,015 | 38,804 | 170,819 | 8,540.95 | 8.87 s | 177.49 s |

## Findings

- **Standard questions reached a recall plateau.** With the threshold, Fact Recall reached 87.50% at K=20 and stayed there through K=50. Precision fell from 30.87% to 25.77% over the same cutoffs.
- **Removing the threshold improved entity coverage at depth.** Fact Recall@50 increased from 73.75% to 85.75%. Exhaustive-list recall rose from 5% to 43%, with only one of the five exhaustive cases fully covered in the unfiltered run. The threshold therefore appears to exclude useful evidence on this workload, although separate judge calls limit causal attribution.
- **The larger budget recovered multi-hop evidence.** Without the threshold, simple, cross-movie, and multi-hop categories all achieved 100% Fact Recall@50. Multi-hop also achieved 100% at K=50 with the threshold, compared with 60% at K=10 in that run. This demonstrates evidence recovery for the tested questions. The evaluation does not measure whether an agent correctly reasons over that evidence.
- **Higher recall came with more irrelevant context.** With 50 passages per entity query and 12.40% mean Precision@50, the unfiltered run averaged 6.2 relevant and 43.8 irrelevant passages. It completed more fact sets at K=50, while PASS fell from 9/20 to 8/20 under the original top-five and top-ten criteria.

Exhaustive enumeration remained the hardest category. A similarity-ranked list can contain many near-duplicate passages about the same film while pushing other valid films below the cutoff. Each film in a complete list needs its own supporting evidence. Finding one strong match is enough for hit rate and often enough for a simple question, but yields only partial recall for an exhaustive relationship query.

## Why evaluate Neo4j next

The clearest candidate for graph retrieval is exhaustive enumeration of known credits. An explicit film–person relationship could let the system retrieve all documented films directed by a given person and then return only the source passages that support those credits. Traversing typed relationships could also give a predictable way to follow multi-hop paths. Both mechanisms could improve selectivity and reduce the context sent to the answering model.

These are hypotheses. Neo4j has yet to be implemented or evaluated. The proposed graph would complement vector retrieval for narrative and descriptive questions where the supporting text matters. Relational queries over normalized credits, metadata filters, and hybrid retrieval are also legitimate ways to improve coverage or selectivity and should be considered when interpreting a graph comparison.

## Limitations

- This is a small, domain-specific benchmark with five questions per entity category. The results characterize this corpus, embedding model, and search configuration.
- Initial judge calibration is limited. Judgments can vary and may depend on how much context the judge sees. At the same K=10 cutoff and distance threshold, entity Fact Recall was 63.75% in the original run and 61.25% in the K50 run. These figures come from separate judgments. They cannot isolate the cause of the difference.
- Recall depends on the completeness of reference facts. Open-ended answers outside the verified pool may receive less credit than they deserve.
- Judge token volume and latency measure evaluation overhead. They are separate from retrieval latency, answer-generation cost, and end-to-end production agent performance.
- Graph traversal can enumerate only the relationships that ingestion captured and resolved correctly. Missing links, duplicate entities, and mistaken credits can still limit coverage.

## Criteria for a successful graph retrieval comparison

Use the same corpus snapshot, questions, reference facts, and semantic judging methodology wherever applicable. Compare at matched evidence budgets and report results by category.

- Improve exhaustive-list Fact Recall and complete coverage against the strongest tested vector configuration.
- Achieve high precision and reliable multi-hop fact coverage with fewer retrieved passages.
- Measure retrieval latency and evidence volume separately from judge overhead, and demonstrate comparable or better retrieval efficiency.
- Link every returned relationship and path to supporting passages in the original corpus so results can be checked.
