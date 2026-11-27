"""Evaluate the same labeled movie queries against either retrieval backend."""

import asyncio
import json
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from time import perf_counter
from uuid import uuid4

from asgiref.sync import sync_to_async
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db import connections
from langsmith import Client, trace, tracing_context
from openai import AsyncOpenAI

from movies.evaluations.entity_retrieval_cases import ENTITY_RETRIEVAL_CASES
from movies.evaluations.retrieval_judge import (
    METHODOLOGY_VERSION, PROMPT_VERSION, judge_retrieval,
)
from movies.evaluations.retrieval_metrics import METRICS, score
from movies.evaluations.standard_retrieval_cases import STANDARD_RETRIEVAL_CASES
from movies.retrieval import pgvector_search, weaviate_search
from movies.retrieval.common import DEFAULT_MAX_DISTANCE


BACKENDS = {"pgvector": pgvector_search.search, "weaviate": weaviate_search.search}


SUITES = {"standard": STANDARD_RETRIEVAL_CASES, "entity": ENTITY_RETRIEVAL_CASES}


class Command(BaseCommand):
    help = "Evaluate movie retrieval on a shared labeled suite without running the agent."

    def add_arguments(self, parser):
        parser.add_argument("--backend", choices=(*BACKENDS, "both"), default="both")
        parser.add_argument("--suite", choices=(*SUITES, "all"), default="standard")
        parser.add_argument("--validate-judge", action="store_true", help="Run the small hand-labeled judge checks only.")
        parser.add_argument("--max-distance", type=float, default=DEFAULT_MAX_DISTANCE)
        parser.add_argument("--output", type=Path, help="Write scores and ranked passages as JSON.")

    def handle(self, *args, **options):
        max_distance = options["max_distance"]
        if not 0 <= max_distance <= 2:
            raise CommandError("--max-distance must be between 0 and 2.")

        if not settings.OPENAI_API_KEY:
            raise CommandError("Set OPENAI_API_KEY to run the retrieval judge.")

        if options["validate_judge"]:
            asyncio.run(self._validate_judge())
            return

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
                    **self._judge_metadata(),
                    **({"suites": reports} if suite == "all" else {"backends": reports[suite]}),
                }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            except OSError as error:
                raise CommandError(f"Could not write {output}: {error}") from error

        if any(report["errors"] for backends in reports.values() for report in backends.values()):
            raise CommandError("One or more retrieval cases could not run.")

    async def _validate_judge(self):
        from movies.evaluations.judge_validation import VALIDATION_EXAMPLES

        failures = 0
        async with AsyncOpenAI(api_key=settings.OPENAI_API_KEY, max_retries=0, timeout=60) as client:
            for example in VALIDATION_EXAMPLES:
                try:
                    judged = await judge_retrieval(client, settings.RETRIEVAL_JUDGE_MODEL, example.case, example.passages)
                    scores = score(example.case, judged.judgment)
                    matches = (
                        scores["relevant_ranks"] == list(example.relevant_ranks)
                        and scores["supported_fact_ids_at_10"] == list(example.supported_facts)
                    )
                    failures += not matches
                    self.stdout.write(json.dumps({
                        "example": example.name, "matches_expected": matches,
                        "expected_relevant_ranks": example.relevant_ranks,
                        "expected_supported_facts": example.supported_facts,
                        "judgment": judged.judgment.model_dump(mode="json"),
                        "model": judged.model,
                        "usage": judged.usage,
                        "latency_seconds": judged.latency_seconds,
                        "metrics": scores["metrics"],
                    }, ensure_ascii=False))
                except Exception as error:
                    failures += 1
                    self.stderr.write(f"{example.name}: {type(error).__name__}: {error}")
        if failures:
            raise CommandError(f"{failures} judge validation checks failed.")

    async def _run(self, suites, selected, max_distance, client):
        try:
            evaluation_id = str(uuid4())
            reports = {}
            async with AsyncOpenAI(api_key=settings.OPENAI_API_KEY, max_retries=0, timeout=60) as judge_client:
                for suite in suites:
                    self.stdout.write(f"\nSuite: {suite}")
                    reports[suite] = await self._evaluate(
                        suite, selected, max_distance, client, evaluation_id, judge_client,
                    )
            return reports
        finally:
            await sync_to_async(connections.close_all)()

    @staticmethod
    def _judge_metadata():
        return {
            "judge_model": settings.RETRIEVAL_JUDGE_MODEL,
            "judge_prompt_version": PROMPT_VERSION,
            "evaluation_methodology_version": METHODOLOGY_VERSION,
        }

    async def _evaluate(self, suite, selected, max_distance, client, evaluation_id, judge_client):
        reports = {}
        for backend in selected:
            cases = []
            for case in SUITES[suite]:
                row = {**asdict(case), **self._judge_metadata()}
                started = perf_counter()
                stage = "retrieval"
                try:
                    span = trace(
                        f"movie_retrieval:{backend}", run_type="retriever", client=client,
                        inputs={
                            "query": case.query, "reference_facts": case.facts,
                            "required_fact_count": case.target, "max_distance": max_distance, "limit": 10,
                        },
                        metadata={
                            "backend": backend, "case_id": case.id,
                            "evaluation_id": evaluation_id, "suite": suite,
                            **self._judge_metadata(),
                        },
                        tags=["retrieval-eval", backend, f"suite:{suite}"],
                    ) if client is not None else nullcontext()
                    with span as run:
                        if run is not None:
                            row["langsmith_run_id"] = str(run.id)
                        results = await BACKENDS[backend](case.query, max_distance=max_distance, limit=10)
                        row["results"] = [asdict(result) for result in results]
                        stage = "judge"
                        judged = await judge_retrieval(judge_client, settings.RETRIEVAL_JUDGE_MODEL, case, results)
                        stage = "scoring"
                        row.update(
                            score(case, judged.judgment),
                            judge_judgment=judged.judgment.model_dump(),
                            judge_model_resolved=judged.model,
                            judge_usage=judged.usage,
                            judge_latency_seconds=judged.latency_seconds,
                            evaluation_latency_seconds=perf_counter() - started,
                        )
                        if run is not None:
                            run.end(outputs={
                                key: row[key] for key in (
                                    "results", "metrics", "judge_judgment", "judge_model_resolved",
                                    "judge_usage", "judge_latency_seconds", "evaluation_latency_seconds",
                                )
                            })
                except Exception as error:
                    row.update(error_stage=stage, evaluation_latency_seconds=perf_counter() - started)
                    row["error"] = f"{type(error).__name__}: {error}"
                    self.stderr.write(f"{backend} {case.id}: {stage} error: {row['error']}")
                else:
                    status = "PASS" if row["relevant_passage_at_5"] and row["complete_fact_coverage_at_10"] else "MISS"
                    self.stdout.write(f"{backend} {case.id}: {status}")
                cases.append(row)

            scored = [row["metrics"] for row in cases if "metrics" in row]
            summary = {
                "metrics": {key: mean(row[key] for row in scored) if scored else None for key in METRICS},
                "scored": len(scored),
                "relevant_passage_at_5": sum(row.get("relevant_passage_at_5", False) for row in cases),
                "complete_fact_coverage_at_10": sum(row.get("complete_fact_coverage_at_10", False) for row in cases),
                "errors": sum("error" in row for row in cases),
                "total": len(cases),
            }
            reports[backend] = {**summary, "cases": cases}

        self.stdout.write("\nBackend     Passage@5   Complete facts@10   Errors")
        for backend, report in reports.items():
            total = report["total"]
            passage_score = f"{report['relevant_passage_at_5']}/{total}"
            coverage_score = f"{report['complete_fact_coverage_at_10']}/{total}"
            self.stdout.write(
                f"{backend:<11} {passage_score:<11} {coverage_score:<21} {report['errors']}"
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
