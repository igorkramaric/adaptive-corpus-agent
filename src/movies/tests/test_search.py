from unittest.mock import patch

from asgiref.sync import iscoroutinefunction
from django.test import TestCase
from django.urls import reverse

from movies.models import Movie, ParagraphChunk
from movies.views import api_search


QUERY_VECTOR = [1.0] + [0.0] * 383


class MovieSearchTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.movie = Movie.objects.create(title="Jaws", year=1975)

    def chunk(self, vector, order, text="A passage about the actors."):
        return ParagraphChunk.objects.create(
            movie=self.movie, section="Production", subsection="Casting",
            text=text, order=order, embedding=vector,
        )

    @patch("movies.retrieval.search.encode_query", return_value=QUERY_VECTOR)
    def test_async_endpoint_filters_orders_and_returns_movie_metadata(self, encode):
        farther = self.chunk([0.8, 0.6] + [0.0] * 382, 0)
        boundary = self.chunk([0.0, 1.0] + [0.0] * 382, 1)
        closest = self.chunk(QUERY_VECTOR, 2, "Roy Scheider played Brody.")
        self.assertTrue(iscoroutinefunction(api_search))
        # One count plus one joined result query; no extra movie lookups.
        with self.assertNumQueries(2):
            response = self.client.get(reverse("movie-search"), {"q": "  cast of Jaws  "})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual((data["count"], data["total_count"]), (2, 2))
        self.assertEqual([row["id"] for row in data["results"]], [closest.pk, farther.pk])
        self.assertAlmostEqual(data["results"][0]["distance"], 0)
        self.assertAlmostEqual(data["results"][1]["distance"], 0.2, places=6)
        self.assertEqual(data["results"][0]["movie"], {"title": "Jaws", "year": 1975})
        self.assertEqual(data["results"][0]["section"], "Production")
        self.assertEqual(data["results"][0]["subsection"], "Casting")
        self.assertEqual(data["results"][0]["text"], closest.text)
        encode.assert_called_once_with("cast of Jaws")
        response = self.client.get(reverse("movie-search"), {"q": "cast", "max_distance": "1"})
        self.assertNotIn(boundary.pk, [row["id"] for row in response.json()["results"]])
        response = self.client.get(reverse("movie-search"), {"q": "cast", "max_distance": "0"})
        self.assertEqual(response.json()["count"], 0)

    @patch("movies.retrieval.search.encode_query", return_value=QUERY_VECTOR)
    def test_results_are_capped_but_total_count_includes_all_matches(self, encode):
        ParagraphChunk.objects.bulk_create([
            ParagraphChunk(movie=self.movie, text=f"Passage {i}", order=i, embedding=QUERY_VECTOR)
            for i in range(105)
        ])
        response = self.client.get(reverse("movie-search"), {"q": "Jaws", "max_distance": ""})
        data = response.json()
        self.assertEqual(data["total_count"], 105)
        self.assertEqual(data["count"], 100)
        ids = [row["id"] for row in data["results"]]
        self.assertEqual(ids, list(self.movie.chunks.order_by("pk").values_list("pk", flat=True)[:100]))

    @patch("movies.retrieval.search.encode_query")
    def test_invalid_input_is_rejected_before_loading_the_model(self, encode):
        for params in [{}, {"q": "  "}] + [
            {"q": "Jaws", "max_distance": value} for value in ["bad", "nan", "inf", "-0.1", "2.1"]
        ]:
            with self.subTest(params=params):
                response = self.client.get(reverse("movie-search"), params)
                self.assertEqual(response.status_code, 400)
                self.assertIn("error", response.json())
        encode.assert_not_called()

    def test_playground_renders_the_form_and_default_threshold(self):
        response = self.client.get(reverse("search-playground"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'value="0.5"')
        self.assertContains(response, reverse("movie-search"))
        self.assertContains(response, 'id="summary"')
