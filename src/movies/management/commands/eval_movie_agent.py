import asyncio
import json
import traceback
from pathlib import Path
from time import perf_counter

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from movies.agent.loop import AgentLoop
from movies.evaluations.cases import EVAL_CASES


class Command(BaseCommand):
    help = "Run the editable movie-agent evaluation cases against the real agent."
    requires_system_checks = []

    def add_arguments(self, parser):
        parser.add_argument(
            "--output",
            help="Optional path for JSON results, relative to the current directory.",
        )

    def handle(self, *args, **options):
        if not settings.OPENAI_API_KEY:
            raise CommandError("Set OPENAI_API_KEY before running eval_movie_agent.")

        results = asyncio.run(self._run_cases())
        output_path = options["output"]
        if output_path:
            self._write_results(Path(output_path), results)
        self._print_summary(results)

    async def _run_cases(self):
        results = []
        total = len(EVAL_CASES)
        for index, case in enumerate(EVAL_CASES, start=1):
            started = perf_counter()
            result = {
                **case,
                "actual_response": None,
                "follow_up_returned": None,
                "run_succeeded": False,
                "expectation_met": False,
                "error": None,
                "error_summary": None,
            }
            try:
                reply = await AgentLoop(
                    case["question"], output=lambda _: None
                ).run_one_turn()
                result.update(
                    actual_response=reply.text,
                    follow_up_returned=reply.needs_follow_up,
                    run_succeeded=True,
                    expectation_met=(
                        "follow_up" if reply.needs_follow_up else "answer"
                    ) == case["expected_behavior"],
                )
            except Exception as error:
                result["error"] = "".join(traceback.format_exception(error))
                result["error_summary"] = self._error_summary(error)
            result["elapsed_seconds"] = round(perf_counter() - started, 2)
            results.append(result)
            self.stdout.write(self._case_status(index, total, result))
        return results

    @staticmethod
    def _case_status(index, total, result):
        if not result["run_succeeded"]:
            outcome = f"ERROR: {result['error_summary']}"
        elif result["expectation_met"]:
            outcome = "MATCH"
        else:
            outcome = "MISMATCH"
        return (
            f"[{index}/{total}] {result['id']}: {outcome} "
            f"({result['elapsed_seconds']:.2f}s)"
        )

    @staticmethod
    def _error_summary(error):
        while getattr(error, "exceptions", None):
            error = error.exceptions[0]
        return f"{type(error).__name__}: {error}"

    def _write_results(self, path, results):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(results, indent=2) + "\n")
        self.stdout.write(f"Saved results to {path}")

    def _print_summary(self, results):
        completed = sum(result["run_succeeded"] for result in results)
        matched = sum(result["expectation_met"] for result in results)
        self.stdout.write(
            self.style.SUCCESS(
                f"\n{len(results)} cases: {completed} completed, "
                f"{len(results) - completed} errors, "
                f"{matched} expected behaviors matched."
            )
        )
