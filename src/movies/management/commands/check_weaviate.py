from django.core.management.base import BaseCommand, CommandError

from movies.weaviate import weaviate_client


class Command(BaseCommand):
    help = "Check that the configured Weaviate instance is ready."
    requires_system_checks = []

    def handle(self, *args, **options):
        try:
            with weaviate_client() as client:
                is_ready = client.is_ready()
        except Exception as error:
            raise CommandError(f"Could not connect to Weaviate: {error}") from error

        if not is_ready:
            raise CommandError("Weaviate is not ready.")
        self.stdout.write(self.style.SUCCESS("Weaviate OK"))
