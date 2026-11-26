"""Evaluate the same labeled movie queries against either retrieval backend."""

import asyncio
import json
from contextlib import nullcontext
from dataclasses import asdict
from math import log2
from pathlib import Path
from statistics import mean
from uuid import uuid4

from asgiref.sync import sync_to_async
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db import connections
from langsmith import Client, trace, tracing_context

from movies.evaluations.entity_retrieval_cases import ENTITY_RETRIEVAL_CASES
from movies.evaluations.standard_retrieval_cases import STANDARD_RETRIEVAL_CASES
from movies.retrieval import pgvector_search, weaviate_search
from movies.retrieval.common import DEFAULT_MAX_DISTANCE


BACKENDS = {"pgvector": pgvector_search.search, "weaviate": weaviate_search.search}


SUITES = {"standard": STANDARD_RETRIEVAL_CASES, "entity": ENTITY_RETRIEVAL_CASES}


METRICS = (
    "hit_rate_at_5", "precision_at_5", "precision_at_10", "title_recall_at_5",
    "title_recall_at_10", "mrr_at_10", "title_ndcg_at_10", "title_coverage_at_10",
)


def normalize(text):
    return " ".join(text.casefold().replace("’", "'").split())


def score(case, results):
    evidence_by_movie = {
        (normalize(label.title), label.year): label for label in case.evidence
    }
    relevant_ranks = []
    supported = {}
    first_title_ranks = []
    supported_at_5 = set()
    for rank, result in enumerate(results[:10], start=1):
        key = (normalize(result.movie), result.year)
        label = evidence_by_movie.get(key)
        if label and any(normalize(phrase) in normalize(result.text) for phrase in label.passages):
            relevant_ranks.append(rank)
            if key not in supported:
                first_title_ranks.append(rank)
            if rank <= 5:
                supported_at_5.add(key)
            supported[key] = {"title": label.title, "year": label.year}

    hits_at_5 = sum(rank <= 5 for rank in relevant_ranks)
    ideal_dcg = sum(1 / log2(rank + 1) for rank in range(1, min(10, len(evidence_by_movie)) + 1))
    return {
        "metrics": {
            "hit_rate_at_5": float(hits_at_5 > 0),

            "precision_at_5": hits_at_5 / 5,
            "precision_at_10": len(relevant_ranks) / 10,

            "title_recall_at_5": len(supported_at_5) / len(evidence_by_movie),
            "title_recall_at_10": len(supported) / len(evidence_by_movie),

            "mrr_at_10": 1 / relevant_ranks[0] if relevant_ranks else 0.0,

            "title_ndcg_at_10": sum(1 / log2(rank + 1) for rank in first_title_ranks) / ideal_dcg,

            "title_coverage_at_10": min(len(supported) / case.required_titles, 1.0),
        },
        "relevant_passage_at_5": hits_at_5 > 0,
        "enough_supported_titles_at_10": len(supported) >= case.required_titles,
        "supported_titles_at_10": list(supported.values()),
        "relevant_ranks": relevant_ranks,
    }


class Command(BaseCommand):
    help = "Evaluate movie retrieval on a shared labeled suite without running the agent."

    def add_arguments(self, parser):
        parser.add_argument("--backend", choices=(*BACKENDS, "both"), default="both")
        parser.add_argument("--suite", choices=(*SUITES, "all"), default="standard")
        parser.add_argument("--max-distance", type=float, default=DEFAULT_MAX_DISTANCE)
        parser.add_argument("--output", type=Path, help="Write scores and ranked passages as JSON.")

    def handle(self, *args, **options):
        max_distance = options["max_distance"]
        if not 0 <= max_distance <= 2:
            raise CommandError("--max-distance must be between 0 and 2.")

        backend = options["backend"]
        selected = BACKENDS if backend == "both" else (backend,)
        suite = options["suite"]
        suites = SUITES if suite == "all" else (suite,)
        client = Client(api_key=settings.LANGSMITH_API_KEY) if settings.LANGSMITH_TRACING else None
        project = f"{settings.LANGSMITH_PROJECT}-retrieval"
        with tracing_context(enabled=client is not None, project_name=project):
            reports = asyncio.run(self._run(suites, selected, max_distance, client))
        if client is not None:
            self._publish_feedback(client, reports, project)
        output = options["output"]
        if output:
            try:
                output.write_text(json.dumps({
                    "max_distance": max_distance,
                    "suite": suite,
                    **({"suites": reports} if suite == "all" else {"backends": reports[suite]}),
                }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            except OSError as error:
                raise CommandError(f"Could not write {output}: {error}") from error

        if any(report["errors"] for backends in reports.values() for report in backends.values()):
            raise CommandError("One or more retrieval cases could not run.")

    async def _run(self, suites, selected, max_distance, client):
        try:
            evaluation_id = str(uuid4())
            reports = {}
            for suite in suites:
                self.stdout.write(f"\nSuite: {suite}")
                reports[suite] = await self._evaluate(suite, selected, max_distance, client, evaluation_id)
            return reports
        finally:
            await sync_to_async(connections.close_all)()

    async def _evaluate(self, suite, selected, max_distance, client, evaluation_id):
        reports = {}
        for backend in selected:
            cases = []
            for case in SUITES[suite]:
                row = asdict(case)
                try:
                    span = trace(
                        f"movie_retrieval:{backend}", run_type="retriever", client=client,
                        inputs={"query": case.query, "max_distance": max_distance, "limit": 10},
                        metadata={
                            "backend": backend, "case_id": case.id,
                            "evaluation_id": evaluation_id, "suite": suite,
                        },
                        tags=["retrieval-eval", backend, f"suite:{suite}"],
                    ) if client is not None else nullcontext()
                    with span as run:
                        if run is not None:
                            row["langsmith_run_id"] = str(run.id)
                        results = await BACKENDS[backend](case.query, max_distance=max_distance, limit=10)
                        row.update(score(case, results), results=[asdict(result) for result in results])
                        if run is not None:
                            run.end(outputs={"results": row["results"], "metrics": row["metrics"]})
                except Exception as error:
                    row["error"] = f"{type(error).__name__}: {error}"
                    self.stderr.write(f"{backend} {case.id}: {row['error']}")
                else:
                    status = "PASS" if row["relevant_passage_at_5"] and row["enough_supported_titles_at_10"] else "MISS"
                    self.stdout.write(f"{backend} {case.id}: {status}")
                cases.append(row)

            scored = [row["metrics"] for row in cases if "metrics" in row]
            summary = {
                "metrics": {key: mean(row[key] for row in scored) if scored else None for key in METRICS},
                "scored": len(scored),
                "relevant_passage_at_5": sum(row.get("relevant_passage_at_5", False) for row in cases),
                "enough_supported_titles_at_10": sum(row.get("enough_supported_titles_at_10", False) for row in cases),
                "errors": sum("error" in row for row in cases),
                "total": len(cases),
            }
            reports[backend] = {**summary, "cases": cases}

        self.stdout.write("\nBackend     Passage@5   Supported titles@10   Errors")
        for backend, report in reports.items():
            total = report["total"]
            passage_score = f"{report['relevant_passage_at_5']}/{total}"
            title_score = f"{report['enough_supported_titles_at_10']}/{total}"
            self.stdout.write(
                f"{backend:<11} {passage_score:<11} {title_score:<21} {report['errors']}"
            )
        self.stdout.write("\nMean retrieval metrics (0–1, successful queries only)")
        self.stdout.write(f"{'Metric':<25}" + "".join(f"{backend:>12}" for backend in reports))
        for key in METRICS:
            values = [report["metrics"][key] for report in reports.values()]
            cells = [f"{value:.4f}" if value is not None else "n/a" for value in values]
            self.stdout.write(f"{key:<25}" + "".join(f"{cell:>12}" for cell in cells))
        return reports

    def _publish_feedback(self, client, reports, project):
        try:
            client.flush()
            for report in (report for backends in reports.values() for report in backends.values()):
                for row in report["cases"]:
                    if "metrics" not in row:
                        continue
                    run_id = row["langsmith_run_id"]
                    for key, value in row["metrics"].items():
                        client.create_feedback(run_id=run_id, trace_id=run_id, key=key, score=round(value, 4))
            client.flush()
        except Exception as error:
            self.stderr.write(f"LangSmith publishing failed: {error}")
        else:
            self.stdout.write(f"LangSmith scores published to tracing project {project}.")
