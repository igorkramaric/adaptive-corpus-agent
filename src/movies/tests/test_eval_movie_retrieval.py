from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

from django.test import SimpleTestCase

from movies.evaluations.retrieval_cases import Evidence, RetrievalCase
from movies.management.commands.eval_movie_retrieval import Command, score


class RetrievalMetricsTests(SimpleTestCase):
    def test_ranking_metrics_distinguish_passages_and_distinct_titles(self):
        case = RetrievalCase("pair", "Find two films", (
            Evidence("Jaws", 1975, ("Mechanical shark",)),
            Evidence("Alien", 1979, ("Creature design",)),
        ), 2)
        results = [
            SimpleNamespace(movie="Alien", year=1979, text="Unrelated passage"),
            SimpleNamespace(movie="Jaws", year=1975, text="Mechanical shark"),
            SimpleNamespace(movie="Jaws", year=1975, text="Another mechanical shark passage"),
        ]

        metrics = score(case, results)["metrics"]

        self.assertEqual(metrics["precision_at_5"], 0.4)
        self.assertEqual(metrics["precision_at_10"], 0.2)
        self.assertEqual(metrics["mrr_at_10"], 0.5)
        self.assertEqual(metrics["title_recall_at_10"], 0.5)
        self.assertEqual(metrics["title_coverage_at_10"], 0.5)
        self.assertAlmostEqual(metrics["title_ndcg_at_10"], 0.3868528072)
        self.assertEqual(set(score(case, [])["metrics"].values()), {0.0})

    def test_command_traces_ranked_results_and_publishes_case_scores(self):
        from contextlib import nullcontext
        from dataclasses import dataclass
        from unittest.mock import AsyncMock

        from django.core.management import call_command

        @dataclass
        class Passage:
            movie: str = "Jaws"
            year: int = 1975
            text: str = "Mechanical shark"

        case = RetrievalCase("jaws", "What went wrong?", (
            Evidence("Jaws", 1975, ("Mechanical shark",)),
        ))
        run = Mock(id="test-run")
        client = Mock()
        module = "movies.management.commands.eval_movie_retrieval"
        with (
            self.settings(LANGSMITH_TRACING=True, LANGSMITH_API_KEY="test", LANGSMITH_PROJECT="movies"),
            patch(f"{module}.SUITES", {"standard": [case]}),
            patch(f"{module}.BACKENDS", {"pgvector": AsyncMock(return_value=[Passage()])}),
            patch(f"{module}.Client", return_value=client),
            patch(f"{module}.trace", return_value=nullcontext(run)) as trace_run,
        ):
            call_command(Command(), backend="pgvector", stdout=StringIO())

        self.assertEqual(trace_run.call_args.kwargs["metadata"]["case_id"], "jaws")
        self.assertEqual(trace_run.call_args.kwargs["metadata"]["suite"], "standard")
        self.assertIn("suite:standard", trace_run.call_args.kwargs["tags"])
        self.assertEqual(run.end.call_args.kwargs["outputs"]["metrics"]["mrr_at_10"], 1.0)
        client.create_feedback.assert_any_call(
            run_id="test-run", trace_id="test-run", key="precision_at_5", score=0.2,
        )

    def test_all_reports_each_suite_separately(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import AsyncMock

        from django.core.management import call_command

        evidence = (Evidence("Jaws", 1975, ("Mechanical shark",)),)
        suites = {
            "standard": (RetrievalCase("original", "Original question", evidence),),
            "entity": (RetrievalCase("entity", "Entity question", evidence),),
        }
        backend = AsyncMock(return_value=[])
        module = "movies.management.commands.eval_movie_retrieval"
        stdout = StringIO()
        with (
            TemporaryDirectory() as directory,
            self.settings(LANGSMITH_TRACING=False),
            patch(f"{module}.SUITES", suites),
            patch(f"{module}.BACKENDS", {"pgvector": backend}),
        ):
            output = Path(directory) / "results.json"
            call_command(Command(), "--suite", "all", "--backend", "pgvector",
                         "--output", str(output), stdout=stdout)
            report = json.loads(output.read_text())

        self.assertEqual(report["suite"], "all")
        for suite, cases in suites.items():
            summary = report["suites"][suite]["pgvector"]
            self.assertEqual(summary["total"], 1)
            self.assertEqual(summary["cases"][0]["id"], cases[0].id)
            self.assertIn(f"Suite: {suite}", stdout.getvalue())
        self.assertEqual(backend.await_count, 2)
