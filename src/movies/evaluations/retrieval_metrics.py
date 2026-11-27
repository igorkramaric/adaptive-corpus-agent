"""Deterministic metrics over structured relevance judgments."""

from math import log2

METRICS = (
    "hit_rate_at_5", "precision_at_5", "precision_at_10", "fact_recall_at_5",
    "fact_recall_at_10", "mrr_at_10", "ndcg_at_10",
)


def score(case, judgment):
    relevant_ranks = sorted(p.rank for p in judgment.passages if p.relevant and p.rank <= 10)

    def supported_facts(k):
        facts = {fact for p in judgment.passages if p.rank <= k for fact in p.fact_ids}
        facts.update(s.fact_id for s in judgment.joint_support if max(s.ranks) <= k)
        return facts

    facts_at_5 = supported_facts(5)
    facts_at_10 = supported_facts(10)
    hits_at_5 = sum(rank <= 5 for rank in relevant_ranks)
    ideal_dcg = sum(1 / log2(rank + 1) for rank in range(1, len(relevant_ranks) + 1))
    return {
        "metrics": {
            "hit_rate_at_5": float(hits_at_5 > 0),
            "precision_at_5": hits_at_5 / min(5, len(judgment.passages)) if judgment.passages else 0.0,
            "precision_at_10": len(relevant_ranks) / min(10, len(judgment.passages)) if judgment.passages else 0.0,
            "fact_recall_at_5": min(len(facts_at_5), case.target) / case.target,
            "fact_recall_at_10": min(len(facts_at_10), case.target) / case.target,
            "mrr_at_10": 1 / relevant_ranks[0] if relevant_ranks else 0.0,
            "ndcg_at_10": (
                sum(1 / log2(rank + 1) for rank in relevant_ranks) / ideal_dcg if ideal_dcg else 0.0
            ),
        },
        "relevant_passage_at_5": hits_at_5 > 0,
        "complete_fact_coverage_at_10": len(facts_at_10) >= case.target,
        "supported_fact_ids_at_5": sorted(facts_at_5),
        "supported_fact_ids_at_10": sorted(facts_at_10),
        "relevant_ranks": relevant_ranks,
    }
