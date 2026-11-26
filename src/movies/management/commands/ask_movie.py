import asyncio
from argparse import RawDescriptionHelpFormatter
from textwrap import dedent

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from movies.agent.loop import AgentLoop


class Command(BaseCommand):
    help = "Ask one movie question using an OpenAI agent and the local MCP server."
    requires_system_checks = []

    def add_arguments(self, parser):
        parser.formatter_class = RawDescriptionHelpFormatter
        parser.epilog = dedent("""\
            Examples (from the repository root):
              python src/manage.py ask_movie "Who wrote the screenplay for Chinatown?"
              python src/manage.py ask_movie "Compare the filming problems in Jaws and Alien."
              python src/manage.py ask_movie

            With no question, enter one at the You: prompt. If the agent asks
            for clarification, reply with the missing detail (for example, Jaws).
            Type exit or quit to leave.
        """).strip()
        parser.add_argument("question", nargs="?", help="Movie question. Quote it if it contains spaces.")

    def handle(self, *args, **options):
        if not settings.OPENAI_API_KEY:
            raise CommandError("Set OPENAI_API_KEY before running ask_movie.")
        asyncio.run(AgentLoop(options["question"], output=self.stdout.write).run())
