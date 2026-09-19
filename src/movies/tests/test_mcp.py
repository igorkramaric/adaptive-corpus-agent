from unittest.mock import patch

from asgiref.sync import async_to_sync
from django.test import TestCase
from mcp.server.fastmcp.exceptions import ToolError

from movies.mcp.server import mcp
from movies.models import Movie, ParagraphChunk


QUERY_VECTOR = [1.0] + [0.0] * 383


class MovieMCPTests(TestCase):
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

    @patch("movies.retrieval.search.encode_query", return_value=QUERY_VECTOR)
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

    @patch("movies.retrieval.search.encode_query", return_value=QUERY_VECTOR)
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

    @patch("movies.retrieval.search.encode_query")
    def test_only_search_tool_is_registered_and_invalid_limits_are_rejected(self, encode):
        tools = async_to_sync(mcp.list_tools)()
        self.assertEqual([tool.name for tool in tools], ["search_movies"])
        self.assertIn("result", tools[0].outputSchema["properties"])
        with self.assertRaisesMessage(ToolError, "Limit must be a positive integer"):
            async_to_sync(mcp.call_tool)("search_movies", {"query": "actors", "limit": 0})
        encode.assert_not_called()
