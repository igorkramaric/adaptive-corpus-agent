from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db import connection

from movies.dataset_pipeline.ingestion import ingest_file, load_encoder, read_download_report


class Command(BaseCommand):
    help = "Ingest all clean movie JSON files with MiniLM embeddings; replace chunks on reruns."

    def handle(self, *args, **options):
        if connection.vendor != "postgresql":
            raise CommandError("Movie ingestion requires PostgreSQL with pgvector.")
        dataset = settings.BASE_DIR / "movies" / "dataset"
        files = sorted((dataset / "wikitext_clean").glob("*.json"))
        if not files:
            raise CommandError("No JSON files found in dataset/wikitext_clean.")
        report = read_download_report(dataset / "wikitext_download_report.csv")
        self.stdout.write("Loading sentence-transformers/all-MiniLM-L6-v2...")
        encoder = load_encoder()
        created = chunk_count = 0
        for path in files:
            try:
                movie, is_new, count = ingest_file(path, encoder, report)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise CommandError(f"Could not ingest {path.name}: {exc}") from exc
            created += is_new
            chunk_count += count
            self.stdout.write(f"{movie.title} ({movie.year}): {count} chunks")
        self.stdout.write(self.style.SUCCESS(
            f"Ingested {len(files)} movies ({created} created, {len(files) - created} updated); "
            f"stored {chunk_count} chunks with 384-dimensional embeddings."
        ))
