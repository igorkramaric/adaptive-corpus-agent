import asyncio

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from movies.agent.loop import AgentLoop


class Command(BaseCommand):
    help = "Ask one movie question using an OpenAI agent and the local MCP server."
    requires_system_checks = []

    def add_arguments(self, parser):
        parser.add_argument("question", nargs="?")

    def handle(self, *args, **options):
        if not settings.OPENAI_API_KEY:
            raise CommandError("Set OPENAI_API_KEY before running ask_movie.")
        asyncio.run(AgentLoop(options["question"], output=self.stdout.write).run())
