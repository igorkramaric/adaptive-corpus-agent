import json

from django.core.management.base import BaseCommand

from movies.procedural_memory import clear_procedures, list_procedures, store_procedure


DEFAULT_SITUATION = (
    "The user asks about an entity outside the scope of a specialized knowledge base. "
    "Retrieved documents mention that entity incidentally but do not directly answer "
    "the user's question."
)
DEFAULT_PROCEDURE = (
    "Do not initiate a follow-up search solely because retrieved documents mention "
    "the requested entity. Evaluate whether the documents actually answer the user's "
    "question and whether additional searching would be useful given the knowledge "
    "base's scope."
)


class Command(BaseCommand):
    help = "Inspect or clear persistent procedural memory."
    requires_system_checks = []

    def add_arguments(self, parser):
        parser.add_argument("action", choices=["list", "stats", "clear", "add"])
        parser.add_argument("--situation", default=DEFAULT_SITUATION)
        parser.add_argument("--procedure", default=DEFAULT_PROCEDURE)

    def handle(self, *args, **options):
        action = options["action"]
        if action == "add":
            key = store_procedure(
                options["situation"],
                options["procedure"],
                {"decision": "NO_FOLLOW_UP"},
            )
            self.stdout.write(self.style.SUCCESS(f"Stored procedural memory {key}."))
            return
        if action == "clear":
            self.stdout.write(self.style.SUCCESS(f"Cleared {clear_procedures()} procedural memories."))
            return
        memories = list_procedures()
        if action == "stats":
            size = sum(len(json.dumps(item.value)) for item in memories)
            self.stdout.write(f"{len(memories)} procedural memories ({size} bytes of JSON).")
            return
        for item in memories:
            self.stdout.write(f"{item.key}: {json.dumps(item.value, ensure_ascii=False)}")
