import json
import re
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from django.core.management import call_command
from django.test import TestCase

from movies.dataset_pipeline.ingestion import EMBEDDING_BATCH_SIZE, ingest_file
from movies.models import Movie, ParagraphChunk


class FakeTokenizer:
    def encode(self, text, add_special_tokens=True):
        tokens = re.findall(r"\w+|[^\w\s]", text)
        return ["CLS", *tokens, "SEP"] if add_special_tokens else tokens


class FakeEncoder:
    tokenizer = FakeTokenizer()
    max_seq_length = 256

    def __init__(self):
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append((texts, kwargs))
        return [[1.0] + [0.0] * 383 for _ in texts]


class MovieIngestionTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base_dir = Path(temporary.name)
        self.dataset = self.base_dir / "movies" / "dataset"
        self.clean = self.dataset / "wikitext_clean"
        self.clean.mkdir(parents=True)
        self.path = self.clean / "008_1975_Jaws.json"
        self.document = {
            "title": "Jaws",
            "sections": [
                {"title": "Plot", "paragraphs": ["Brody closes the beach.", "Hooper studies the shark."], "subsections": []},
                {"title": "Production", "paragraphs": ["Production took place at sea."], "subsections": [
                    {"title": "Casting", "paragraphs": ["Roy Scheider played Brody.", "Robert Shaw played Quint."]},
                ]},
            ],
        }
        self.report = {8: {
            "Wikipedia page title": "Jaws (film)",
            "Wikipedia URL": "https://en.wikipedia.org/wiki/Jaws_(film)",
        }}
        self.encoder = FakeEncoder()
        self.write_document()

    def write_document(self):
        self.path.write_text(json.dumps(self.document), encoding="utf-8")

    def ingest(self):
        return ingest_file(self.path, self.encoder, self.report)

    def test_creates_movie_with_source_metadata_and_384_dimensional_vectors(self):
        movie, created, count = self.ingest()
        self.assertTrue(created)
        movie.refresh_from_db()
        self.assertEqual((movie.title, movie.year, movie.rank), ("Jaws", 1975, 8))
        self.assertEqual(movie.wikipedia_title, "Jaws (film)")
        self.assertEqual(movie.wikipedia_url, "https://en.wikipedia.org/wiki/Jaws_(film)")
        self.assertEqual(count, 5)
        self.assertTrue(all(len(chunk.embedding) == 384 for chunk in movie.chunks.all()))

    def test_metadata_order_and_body_text_are_preserved(self):
        movie, _, _ = self.ingest()
        self.assertEqual(list(movie.chunks.values_list("section", "subsection", "text", "order")), [
            ("Plot", "", "Brody closes the beach.", 0),
            ("Plot", "", "Hooper studies the shark.", 1),
            ("Production", "", "Production took place at sea.", 2),
            ("Production", "Casting", "Roy Scheider played Brody.", 3),
            ("Production", "Casting", "Robert Shaw played Quint.", 4),
        ])

    def test_embedding_inputs_are_enriched_but_stored_text_is_not(self):
        movie, _, _ = self.ingest()
        inputs, kwargs = self.encoder.calls[0]
        self.assertEqual(inputs[0], "Movie: Jaws (1975)\nSection: Plot\n\nBrody closes the beach.")
        self.assertEqual(inputs[3], "Movie: Jaws (1975)\nSection: Production\nSubsection: Casting\n\nRoy Scheider played Brody.")
        self.assertNotIn("Subsection:", inputs[0])
        self.assertEqual(movie.chunks.get(order=3).text, "Roy Scheider played Brody.")
        self.assertEqual(len(self.encoder.calls), 1)
        self.assertEqual(kwargs["batch_size"], EMBEDDING_BATCH_SIZE)
        self.assertTrue(kwargs["normalize_embeddings"])

    def test_long_paragraphs_split_without_crossing_boundaries_or_losing_words(self):
        first = " ".join(f"alpha{i}" for i in range(450))
        second = " ".join(f"beta{i}" for i in range(300))
        self.document["sections"][0]["paragraphs"] = [first, second]
        self.write_document()
        movie, _, _ = self.ingest()
        chunks = list(movie.chunks.all())
        plot = [chunk.text for chunk in chunks if chunk.section == "Plot"]
        self.assertGreater(len(plot), 2)
        self.assertTrue(all(text in first or text in second for text in plot))
        self.assertEqual(set(" ".join(plot).split()), set((first + " " + second).split()))
        first_chunks = [text for text in plot if text in first]
        second_chunks = [text for text in plot if text in second]
        self.assertEqual(plot, first_chunks + second_chunks)
        self.assertTrue(set(first_chunks[0].split()) & set(first_chunks[1].split()))
        self.assertEqual([chunk.order for chunk in chunks], list(range(len(chunks))))
        self.assertTrue(all(len(self.encoder.tokenizer.encode(text)) <= 256 for text in self.encoder.calls[0][0]))

    def test_rerun_replaces_chunks_without_duplicate_movies(self):
        movie, _, _ = self.ingest()
        original_pk = movie.pk
        self.document["sections"] = [{"title": "Plot", "paragraphs": ["A replacement paragraph."], "subsections": []}]
        self.write_document()
        movie, created, count = self.ingest()
        self.assertFalse(created)
        self.assertEqual(movie.pk, original_pk)
        self.assertEqual(Movie.objects.count(), 1)
        self.assertEqual(ParagraphChunk.objects.count(), 1)
        self.assertEqual(count, 1)
        self.assertEqual(movie.chunks.get().text, "A replacement paragraph.")

    def test_sentence_punctuation_stays_with_the_preceding_text(self):
        self.document["sections"][0]["paragraphs"] = ["This is a sentence about the film. " * 80]
        self.write_document()
        movie, _, _ = self.ingest()
        chunks = list(movie.chunks.filter(section="Plot"))
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(not chunk.text.startswith(".") for chunk in chunks))

    def test_missing_wikipedia_metadata_is_not_invented(self):
        movie, _, _ = ingest_file(self.path, self.encoder, {})
        self.assertEqual(movie.wikipedia_title, "")
        self.assertEqual(movie.wikipedia_url, "")

    def test_json_metadata_takes_precedence(self):
        self.document.update(year=1976, wikipedia_title="Provided page title", wikipedia_url="https://en.wikipedia.org/wiki/Provided")
        self.write_document()
        movie, _, _ = self.ingest()
        self.assertEqual(movie.year, 1976)
        self.assertEqual(movie.wikipedia_title, "Provided page title")

    def test_bad_embeddings_leave_existing_chunks_untouched(self):
        movie, _, _ = self.ingest()
        original_ids = list(movie.chunks.values_list("id", flat=True))
        with patch.object(self.encoder, "encode", return_value=[[0.0] * 12] * 5):
            with self.assertRaisesMessage(ValueError, "384-dimensional"):
                self.ingest()
        self.assertEqual(list(movie.chunks.values_list("id", flat=True)), original_ids)

    def test_database_failure_rolls_back_chunk_replacement(self):
        movie, _, _ = self.ingest()
        original_ids = list(movie.chunks.values_list("id", flat=True))
        with patch("movies.dataset_pipeline.ingestion.ParagraphChunk.objects.bulk_create", side_effect=RuntimeError("Insert failed")):
            with self.assertRaisesMessage(RuntimeError, "Insert failed"):
                self.ingest()
        self.assertEqual(list(movie.chunks.values_list("id", flat=True)), original_ids)

    def test_command_processes_all_files_and_is_safe_to_rerun(self):
        other = {"title": "Alien", "year": 1979, "sections": [{"title": "Plot", "paragraphs": ["An alien boards the ship."], "subsections": []}]}
        (self.clean / "011_1979_Alien.json").write_text(json.dumps(other))
        with self.settings(BASE_DIR=self.base_dir), patch(
            "movies.management.commands.ingest_movies.load_encoder", return_value=self.encoder,
        ) as load:
            for _ in range(2):
                call_command("ingest_movies", stdout=StringIO())
        self.assertEqual(load.call_count, 2)
        self.assertEqual(Movie.objects.count(), 2)
        self.assertEqual(ParagraphChunk.objects.count(), 6)
        alien = Movie.objects.get(title="Alien")
        self.assertEqual(alien.chunks.get().order, 0)
        self.assertEqual(alien.chunks.get().text, "An alien boards the ship.")
