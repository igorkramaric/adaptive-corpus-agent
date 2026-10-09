from contextlib import nullcontext
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

from django.core.management import call_command
from django.core.management.base import CommandError
from django.test import SimpleTestCase

from movies.weaviate import MOVIE_CHUNK_COLLECTION, create_movie_chunk_collection


class MovieChunkCollectionTests(SimpleTestCase):
    def test_creates_collection_with_self_provided_vectors(self):
        client = Mock()

        create_movie_chunk_collection(client)

        _, options = client.collections.create.call_args
        self.assertEqual(options["name"], MOVIE_CHUNK_COLLECTION)
        self.assertEqual(options["vector_config"].vectorizer.vectorizer.value, "none")
        self.assertEqual(
            [property.name for property in options["properties"]],
            ["movie_title", "year", "section", "subsection", "text", "order"],
        )


class IngestWeaviateCommandTests(SimpleTestCase):
    @patch("movies.management.commands.ingest_weaviate.weaviate_client")
    @patch("movies.management.commands.ingest_weaviate.ParagraphChunk")
    @patch("movies.management.commands.ingest_weaviate.create_movie_chunk_collection")
    def test_ingests_existing_chunk_and_vector(self, create_collection, paragraph_chunk, client_context):
        chunk = SimpleNamespace(
            pk=42,
            movie=SimpleNamespace(title="Jaws", year=1975),
            section="Production",
            subsection="",
            text="A mechanical shark caused delays.",
            order=3,
            embedding=[0.1] * 384,
        )
        queryset = _QuerySet([chunk])
        paragraph_chunk.objects.select_related.return_value.order_by.return_value = queryset

        collection = Mock()
        collection.data.insert_many.return_value = SimpleNamespace(has_errors=False)
        collection.aggregate.over_all.return_value = SimpleNamespace(total_count=1)
        create_collection.return_value = collection
        client = Mock()
        client.collections.exists.return_value = False
        client_context.return_value = nullcontext(client)
        output = StringIO()

        call_command("ingest_weaviate", stdout=output)

        data_object = collection.data.insert_many.call_args.args[0][0]
        self.assertEqual(data_object.properties["movie_title"], "Jaws")
        self.assertEqual(data_object.properties["order"], 3)
        self.assertEqual(data_object.vector, chunk.embedding)
        self.assertIn("1 chunks processed; 1 objects", output.getvalue())

    def test_rejects_nonpositive_limit(self):
        with self.assertRaisesMessage(CommandError, "--limit must be a positive integer"):
            call_command("ingest_weaviate", "--limit", "0")


class _QuerySet(list):
    def iterator(self, chunk_size):
        return iter(self)
