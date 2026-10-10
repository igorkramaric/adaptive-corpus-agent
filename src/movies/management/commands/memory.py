import json

from django.core.management.base import BaseCommand

from movies.procedural_memory import clear_procedures, list_procedures


class Command(BaseCommand):
    help = "Inspect or clear persistent procedural memory."
    requires_system_checks = []

    def add_arguments(self, parser):
        parser.add_argument("action", choices=["list", "stats", "clear"])

    def handle(self, *args, **options):
        action = options["action"]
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
