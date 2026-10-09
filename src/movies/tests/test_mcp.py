from unittest.mock import AsyncMock, patch

from asgiref.sync import async_to_sync
from django.db import connections
from django.test import TestCase
from mcp.server.fastmcp.exceptions import ToolError

from movies.mcp.server import django_lifespan, mcp
from movies.models import Movie, ParagraphChunk
from movies.retrieval.common import MovieSearchResult


QUERY_VECTOR = [1.0] + [0.0] * 383


class MovieMCPTests(TestCase):
    def test_mcp_shutdown_closes_django_connections(self):
        async def close_server():
            async with django_lifespan(None):
                pass

        with patch.object(connections, "close_all") as close_all:
            async_to_sync(close_server)()

        close_all.assert_called_once_with()

    @classmethod
    def setUpTestData(cls):
        jaws = Movie.objects.create(title="Jaws", year=1975)
        alien = Movie.objects.create(title="Alien", year=1979)
        for movie, order, text, vector in [
            (jaws, 0, "A more distant passage.", [0.8, 0.6] + [0.0] * 382),
            (jaws, 1, "Roy Scheider played Brody.", QUERY_VECTOR),
            (jaws, 2, "Outside the threshold.", [0.0, 1.0] + [0.0] * 382),
            (alien, 0, "Sigourney Weaver played Ripley.", QUERY_VECTOR),
        ]:
            ParagraphChunk.objects.create(
                movie=movie, section="Production", subsection="Casting",
                text=text, order=order, embedding=vector,
            )

    @patch("movies.retrieval.common.encode_query", return_value=QUERY_VECTOR)
    def test_tool_returns_structured_filtered_and_ordered_passages(self, encode):
        _, structured = async_to_sync(mcp.call_tool)("search_movies", {
            "query": "  main actors  ", "movie_title": "jAwS", "limit": 10,
        })
        rows = structured["result"]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0], {
            "movie": "Jaws", "year": 1975, "section": "Production",
            "subsection": "Casting", "distance": 0.0,
            "text": "Roy Scheider played Brody.",
        })
        self.assertEqual(rows[1]["text"], "A more distant passage.")
        self.assertAlmostEqual(rows[1]["distance"], 0.2, places=6)
        encode.assert_called_once_with("Movie: jAwS\n\nmain actors")

    @patch("movies.retrieval.common.encode_query", return_value=QUERY_VECTOR)
    def test_optional_movie_filter_limit_and_strict_distance(self, encode):
        def search(**kwargs):
            _, structured = async_to_sync(mcp.call_tool)(
                "search_movies", {"query": "actors", **kwargs},
            )
            return structured["result"]

        self.assertEqual({row["movie"] for row in search()}, {"Jaws", "Alien"})
        self.assertEqual(len(search(limit=1)), 1)
        self.assertEqual(search(movie_title="Unknown movie"), [])
        self.assertEqual(search(max_distance=0), [])
        self.assertEqual(len(search(max_distance=1)), 3)

    @patch("movies.mcp.server.search_weaviate", new_callable=AsyncMock)
    def test_weaviate_tool_returns_the_same_structure(self, backend_search):
        backend_search.return_value = [MovieSearchResult(
            movie="Jaws", year=1975, section="Production", subsection="Casting",
            distance=0.12, text="Roy Scheider played Brody.",
        )]

        _, structured = async_to_sync(mcp.call_tool)("search_movies_weaviate", {
            "query": "main actors", "movie_title": "Jaws",
        })

        self.assertEqual(structured["result"][0]["movie"], "Jaws")
        self.assertEqual(structured["result"][0]["distance"], 0.12)
        backend_search.assert_awaited_once_with("main actors", "Jaws", 0.5, 10)

    @patch("movies.retrieval.common.encode_query")
    def test_search_tools_are_registered_and_invalid_limits_are_rejected(self, encode):
        tools = async_to_sync(mcp.list_tools)()
        self.assertEqual(
            [tool.name for tool in tools],
            ["search_movies_pgvector", "search_movies_weaviate", "search_movies"],
        )
        self.assertTrue(all("result" in tool.outputSchema["properties"] for tool in tools))
        with self.assertRaisesMessage(ToolError, "Limit must be a positive integer"):
            async_to_sync(mcp.call_tool)("search_movies", {"query": "actors", "limit": 0})
        encode.assert_not_called()
