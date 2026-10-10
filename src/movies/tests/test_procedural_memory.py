from io import StringIO

from django.core.management import call_command
from django.test import TestCase

from movies.procedural_memory import clear_procedures, retrieve_procedures, store_procedure


class ProceduralMemoryTests(TestCase):
    def setUp(self):
        clear_procedures()

    def tearDown(self):
        clear_procedures()

    def test_persists_and_retrieves_a_procedure_semantically(self):
        key = store_procedure(
            "A specific question has weak corpus evidence.",
            "State the corpus limitation instead of asking an unhelpful follow-up.",
        )

        results = retrieve_procedures("The corpus lacks evidence for a precise question.")

        self.assertEqual(results[0].key, key)
        self.assertIn("corpus limitation", results[0].value["procedure"])

    def test_memory_commands_list_stats_and_clear(self):
        store_procedure("Ambiguous request", "Ask for the movie title.")
        output = StringIO()
        call_command("memory", "list", stdout=output)
        self.assertIn("Ask for the movie title", output.getvalue())
        output = StringIO()
        call_command("memory", "stats", stdout=output)
        self.assertIn("1 procedural memories", output.getvalue())
        output = StringIO()
        call_command("memory", "clear", stdout=output)
        self.assertIn("Cleared 1", output.getvalue())

    def test_memory_add_inserts_the_default_procedure_once(self):
        call_command("memory", "add")
        call_command("memory", "add")
        results = retrieve_procedures("documents mention an entity incidentally")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].value["metadata"]["decision"], "NO_FOLLOW_UP")
