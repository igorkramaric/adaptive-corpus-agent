import math
from itertools import islice
from uuid import NAMESPACE_URL, uuid5

from django.core.management.base import BaseCommand, CommandError
from weaviate.classes.data import DataObject

from movies.models import ParagraphChunk
from movies.weaviate import MOVIE_CHUNK_COLLECTION, create_movie_chunk_collection, weaviate_client


BATCH_SIZE = 100


class Command(BaseCommand):
    help = "Copy existing movie chunks and MiniLM vectors from PostgreSQL to Weaviate."
    requires_system_checks = []

    def add_arguments(self, parser):
        parser.add_argument("--movie", help="Ingest one movie title (case-insensitive exact match).")
        parser.add_argument("--limit", type=int, help="Ingest at most this many chunks.")
        parser.add_argument("--rebuild", action="store_true", help="Delete and recreate the collection first.")

    def handle(self, *args, **options):
        limit = options["limit"]
        if limit is not None and limit <= 0:
            raise CommandError("--limit must be a positive integer.")

        chunks = ParagraphChunk.objects.select_related("movie").order_by("movie_id", "order")
        if options["movie"]:
            chunks = chunks.filter(movie__title__iexact=options["movie"])
        if limit is not None:
            chunks = chunks[:limit]

        try:
            with weaviate_client() as client:
                collection = self._collection(client, rebuild=options["rebuild"])
                inserted = self._ingest(collection, chunks)
                total_count = collection.aggregate.over_all(total_count=True).total_count
        except Exception as error:
            raise CommandError(f"Could not ingest movie chunks into Weaviate: {error}") from error

        self.stdout.write(self.style.SUCCESS(
            f"Weaviate ingestion complete: {inserted} chunks processed; "
            f"{total_count} objects in {MOVIE_CHUNK_COLLECTION}."
        ))

    @staticmethod
    def _collection(client, *, rebuild):
        exists = client.collections.exists(MOVIE_CHUNK_COLLECTION)
        if rebuild and exists:
            client.collections.delete(MOVIE_CHUNK_COLLECTION)
            exists = False
        if not exists:
            return create_movie_chunk_collection(client)
        return client.collections.use(MOVIE_CHUNK_COLLECTION)

    def _ingest(self, collection, chunks):
        processed = 0
        iterator = chunks.iterator(chunk_size=BATCH_SIZE)
        while batch := list(islice(iterator, BATCH_SIZE)):
            result = collection.data.insert_many([
                DataObject(
                    uuid=uuid5(NAMESPACE_URL, f"movies.paragraphchunk:{chunk.pk}"),
                    properties={
                        "movie_title": chunk.movie.title,
                        "year": chunk.movie.year,
                        "section": chunk.section,
                        "subsection": chunk.subsection,
                        "text": chunk.text,
                        "order": chunk.order,
                    },
                    vector=self._vector(chunk),
                )
                for chunk in batch
            ])
            if result.has_errors:
                first_error = next(iter(result.errors.values()))
                raise RuntimeError(f"Weaviate batch insert failed: {first_error.message}")
            processed += len(batch)
            self.stdout.write(f"Processed {processed} chunks")
        return processed

    @staticmethod
    def _vector(chunk):
        vector = list(chunk.embedding)
        if len(vector) != 384 or not all(math.isfinite(value) for value in vector):
            raise ValueError(f"ParagraphChunk {chunk.pk} does not have a finite 384-dimensional embedding.")
        return vector
