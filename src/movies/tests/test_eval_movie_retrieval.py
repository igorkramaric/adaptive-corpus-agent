from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

from django.test import SimpleTestCase

from movies.evaluations.retrieval_cases import RetrievalCase
from movies.evaluations.retrieval_judge import Judgment, JudgeResult, validate_judgment
from movies.evaluations.retrieval_metrics import score
from movies.management.commands.eval_movie_retrieval import Command


class RetrievalMetricsTests(SimpleTestCase):
    def test_ranking_metrics_and_joint_support_respect_cutoffs(self):
        case = RetrievalCase("pair", "Find two facts", ("Fact A", "Fact B"))
        judgment = Judgment.model_validate({
            "passages": [
                {"rank": rank, "relevant": rank in {2, 3, 6}, "fact_ids": [1] if rank in {2, 3} else [],
                 "explanation": "fixture"} for rank in range(1, 7)
            ],
            "joint_support": [{"fact_id": 2, "ranks": [3, 6], "explanation": "fixture"}],
        })
        validate_judgment(judgment, 6, 2)
        result = score(case, judgment)
        self.assertEqual(result["metrics"]["precision_at_5"], 2 / 5)
        self.assertEqual(result["metrics"]["precision_at_10"], 3 / 6)
        self.assertEqual(result["metrics"]["fact_recall_at_5"], 0.5)
        self.assertEqual(result["metrics"]["fact_recall_at_10"], 1.0)
        self.assertEqual(result["metrics"]["mrr_at_10"], 0.5)
        self.assertAlmostEqual(result["metrics"]["ndcg_at_10"], 0.6982, places=3)
        self.assertTrue(result["complete_fact_coverage_at_10"])

    def test_any_two_accepts_different_distinct_facts(self):
        case = RetrievalCase("any", "Find two", ("A", "B", "C"), required_facts=2)
        judgment = Judgment.model_validate({
            "passages": [{"rank": 1, "relevant": True, "fact_ids": [2, 3], "explanation": "fixture"}],
            "joint_support": [],
        })
        self.assertEqual(score(case, judgment)["metrics"]["fact_recall_at_10"], 1.0)
        self.assertEqual(set(score(case, Judgment(passages=[], joint_support=[]))["metrics"].values()), {0.0})
        with self.assertRaisesRegex(ValueError, "every retrieved rank"):
            validate_judgment(judgment, 2, 3)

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

        case = RetrievalCase("jaws", "What went wrong?", ("Shark malfunctioned.",))
        judged = JudgeResult(Judgment.model_validate({
            "passages": [{"rank": 1, "relevant": True, "fact_ids": [1], "explanation": "fixture"}],
            "joint_support": [],
        }), "test-model", {"input_tokens": 10}, 0.1)
        run = Mock(id="test-run")
        client = Mock()
        module = "movies.management.commands.eval_movie_retrieval"
        with (
            self.settings(OPENAI_API_KEY="test", LANGSMITH_TRACING=True, LANGSMITH_API_KEY="test", LANGSMITH_PROJECT="movies"),
            patch(f"{module}.SUITES", {"standard": [case]}),
            patch(f"{module}.BACKENDS", {"pgvector": AsyncMock(return_value=[Passage()])}),
            patch(f"{module}.Client", return_value=client),
            patch(f"{module}.judge_retrieval", new=AsyncMock(return_value=judged)) as judge,
            patch(f"{module}.trace", return_value=nullcontext(run)) as trace_run,
        ):
            call_command(Command(), backend="pgvector", stdout=StringIO())

        judge.assert_awaited_once()
        self.assertEqual(trace_run.call_args.kwargs["metadata"]["case_id"], "jaws")
        self.assertEqual(trace_run.call_args.kwargs["metadata"]["suite"], "standard")
        self.assertIn("suite:standard", trace_run.call_args.kwargs["tags"])
        self.assertEqual(run.end.call_args.kwargs["outputs"]["metrics"]["mrr_at_10"], 1.0)
        client.create_feedback.assert_any_call(
            run_id="test-run", trace_id="test-run", key="precision_at_5", score=1.0,
        )

    def test_all_reports_each_suite_separately(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import AsyncMock

        from django.core.management import call_command

        evidence = ("The shark malfunctioned.",)
        suites = {
            "standard": (RetrievalCase("original", "Original question", evidence),),
            "entity": (RetrievalCase("entity", "Entity question", evidence),),
        }
        backend = AsyncMock(return_value=[])
        module = "movies.management.commands.eval_movie_retrieval"
        stdout = StringIO()
        with (
            TemporaryDirectory() as directory,
            self.settings(OPENAI_API_KEY="test", LANGSMITH_TRACING=False),
            patch(f"{module}.judge_retrieval", new=AsyncMock(return_value=JudgeResult(
                Judgment(passages=[], joint_support=[]), "test-model", None, 0,
            ))),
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

    def test_judge_failure_is_reported_as_an_error(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import AsyncMock

        from django.core.management import CommandError, call_command

        case = RetrievalCase("jaws", "What went wrong?", ("Shark malfunctioned.",))
        module = "movies.management.commands.eval_movie_retrieval"
        stdout = StringIO()
        with (
            TemporaryDirectory() as directory,
            self.settings(OPENAI_API_KEY="test", LANGSMITH_TRACING=False),
            patch(f"{module}.SUITES", {"standard": (case,)}),
            patch(f"{module}.BACKENDS", {"pgvector": AsyncMock(return_value=[])}),
            patch(f"{module}.judge_retrieval", new=AsyncMock(side_effect=ValueError("Invalid ranks"))),
        ):
            output = Path(directory) / "results.json"
            with self.assertRaises(CommandError):
                call_command(
                    Command(), "--backend", "pgvector", "--output", str(output),
                    stdout=stdout, stderr=StringIO(),
                )
            report = json.loads(output.read_text())["backends"]["pgvector"]

        self.assertEqual(report["errors"], 1)
        self.assertEqual(report["scored"], 0)
        self.assertEqual(report["cases"][0]["error_stage"], "judge")
        self.assertNotIn("MISS", stdout.getvalue())

    def test_validate_judge_prints_structured_judgment_as_json(self):
        import json
        from unittest.mock import AsyncMock

        from django.core.management import call_command

        from movies.evaluations.judge_validation import VALIDATION_EXAMPLES

        judged = JudgeResult(Judgment.model_validate({
            "passages": [{
                "rank": 1, "relevant": True, "fact_ids": [1], "explanation": "Supports authorship.",
            }],
            "joint_support": [],
        }), "test-model", {"input_tokens": 10}, 0.1)
        stdout = StringIO()
        with (
            self.settings(OPENAI_API_KEY="test"),
            patch("movies.evaluations.judge_validation.VALIDATION_EXAMPLES", VALIDATION_EXAMPLES[:1]),
            patch(
                "movies.management.commands.eval_movie_retrieval.judge_retrieval",
                new=AsyncMock(return_value=judged),
            ),
        ):
            call_command(Command(), "--validate-judge", stdout=stdout)

        row = json.loads(stdout.getvalue())
        self.assertTrue(row["matches_expected"])
        self.assertEqual(row["judgment"]["passages"][0]["fact_ids"], [1])
