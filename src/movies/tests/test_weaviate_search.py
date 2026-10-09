from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

from asgiref.sync import async_to_sync
from django.test import SimpleTestCase

from movies.retrieval.weaviate_search import _search, search


QUERY_VECTOR = [1.0] + [0.0] * 383


class WeaviateSearchTests(SimpleTestCase):
    @patch("movies.retrieval.weaviate_search.weaviate_client")
    def test_returns_weaviate_metadata_in_the_shared_result_shape(self, client_context):
        response = SimpleNamespace(objects=[
            SimpleNamespace(
                properties={
                    "movie_title": "Jaws", "year": 1975, "section": "Production",
                    "subsection": "Casting", "text": "Roy Scheider played Brody.", "order": 1,
                },
                metadata=SimpleNamespace(score=0.12),
            ),
        ])
        collection = Mock()
        collection.query.hybrid.return_value = response
        client = Mock()
        client.collections.use.return_value = collection
        client_context.return_value = nullcontext(client)

        results = _search("main actors", QUERY_VECTOR, "Jaws", 0.5, 10)

        self.assertEqual(results[0].movie, "Jaws")
        self.assertEqual(results[0].distance, 0.12)
        kwargs = collection.query.hybrid.call_args.kwargs
        self.assertEqual(kwargs["query"], "main actors")
        self.assertEqual(kwargs["vector"], QUERY_VECTOR)
        self.assertEqual(kwargs["alpha"], 0.5)
        self.assertEqual(kwargs["max_vector_distance"], 0.5)
        self.assertEqual(kwargs["limit"], 10)

    @patch("movies.retrieval.weaviate_search._search")
    @patch("movies.retrieval.common.encode_query", return_value=QUERY_VECTOR)
    def test_uses_the_shared_query_embedding(self, encode, backend_search):
        backend_search.return_value = []

        async_to_sync(search)("  actors  ", "Jaws", 0.5, 10)

        encode.assert_called_once_with("Movie: Jaws\n\nactors")
        backend_search.assert_called_once_with("actors", QUERY_VECTOR, "Jaws", 0.5, 10)
