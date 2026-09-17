import csv
import json
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError

from django.core.management import call_command
from django.core.management.base import CommandError
from django.test import SimpleTestCase

from movies.management.commands.import_wikitext import Command, TITLE_FIELDS


class ImportWikitextTests(SimpleTestCase):
    def test_nonfilm_search_results_are_rejected(self):
        command = Command()
        for title, page_title, description in [
            ("American Graffitti", "Graffiti", "Drawings and paintings on walls"),
            ("Badlands", "Annette Badland", "British actress (born 1950)"),
            ("National Lampoon’s Animal House", "The National Lampoon Show", "1970s American stage show"),
        ]:
            with self.subTest(title=title):
                self.assertFalse(command.is_movie_match({"title": page_title, "description": description}, title))

    def test_film_metadata_accepts_api_titles_and_alternate_names(self):
        command = Command()
        for source, candidate in [
            ("American Graffitti", "American Graffiti"),
            ("Celine and Julie Go Boating", "Céline and Julie Go Boating"),
            ("Don’t Look Now", "Don't Look Now"),
            ("The Life of Brian", "Monty Python's Life of Brian"),
            ("National Lampoon’s Animal House", "Animal House"),
        ]:
            with self.subTest(source=source):
                self.assertTrue(command.is_movie_match({"title": candidate, "description": "1973 comedy film"}, source))

    def test_download_preserves_wikitext_and_writes_report(self):
        raw = "{{Infobox film\n| name = Monty Python\n}}\n'''Original''' &amp; [[Link]]\n\n"
        page = {
            "title": "Monty Python and the Holy Grail",
            "fullurl": "https://en.wikipedia.org/wiki/Monty_Python_and_the_Holy_Grail",
            "revisions": [{"slots": {"main": {"contentmodel": "wikitext", "content": raw}}}],
        }
        responses = [
            {"query": {"pages": [{"pageid": 19701, "index": 1, "title": page["title"], "description": "1975 comedy film"}]}},
            {"query": {"pages": [page]}},
        ]
        with TemporaryDirectory() as directory, self.settings(BASE_DIR=Path(directory)):
            dataset = Path(directory) / "movies" / "dataset"
            dataset.mkdir(parents=True)
            with (dataset / "titles.csv").open("w", newline="") as source:
                writer = csv.writer(source)
                writer.writerow(TITLE_FIELDS)
                writer.writerow(["013", "1975", page["title"]])
            with patch.object(Command, "api_request", side_effect=responses) as api:
                call_command("import_wikitext", stdout=StringIO())
            self.assertEqual(api.call_args_list[0].kwargs["gsrsearch"], "Monty Python and the Holy Grail 1975 film")
            self.assertEqual(api.call_args_list[1].kwargs["pageids"], 19701)
            self.assertEqual(api.call_args_list[1].kwargs["rvprop"], "content")
            self.assertEqual(api.call_args_list[1].kwargs["rvslots"], "main")
            with patch.object(Command, "api_request") as api:
                call_command("import_wikitext", stdout=StringIO())
            api.assert_not_called()
            path = dataset / "wikitext" / "013_1975_Monty_Python_and_the_Holy_Grail.txt"
            self.assertEqual(path.read_bytes(), raw.encode("utf-8"))
            with (dataset / "wikitext_download_report.csv").open(newline="") as report:
                rows = list(csv.DictReader(report))
            self.assertEqual(rows, [{
                "rolling stone rank": "013", "year": "1975", "movie title": page["title"],
                "Wikipedia page title": page["title"], "Wikipedia URL": page["fullurl"],
            }])

    def test_unrelated_search_result_is_rejected(self):
        with patch.object(Command, "api_request", return_value={
            "query": {"search": [{"pageid": 1, "title": "List of films", "snippet": "1975 film"}]},
        }):
            with self.assertRaisesMessage(CommandError, "No matching Wikipedia film article"):
                Command().find_article("Monty Python and the Holy Grail", "1975")

    def test_failed_download_is_reported_and_remaining_movies_are_attempted(self):
        with TemporaryDirectory() as directory, self.settings(BASE_DIR=Path(directory)):
            dataset = Path(directory) / "movies" / "dataset"
            dataset.mkdir(parents=True)
            with (dataset / "titles.csv").open("w", newline="") as source:
                writer = csv.writer(source)
                writer.writerow(TITLE_FIELDS)
                writer.writerows([["002", "1974", "Blazing Saddles"], ["001", "1974", "The Godfather Part II"]])
            with patch.object(Command, "find_article", side_effect=CommandError("No match")) as find:
                with self.assertRaisesMessage(CommandError, "2 downloads failed"):
                    call_command("import_wikitext", stdout=StringIO(), stderr=StringIO())
            self.assertEqual(find.call_count, 2)
            with (dataset / "wikitext_download_report.csv").open(newline="") as report:
                rows = list(csv.DictReader(report))
            self.assertEqual([row["rolling stone rank"] for row in rows], ["001", "002"])
            self.assertTrue(all(row["Wikipedia page title"] == row["Wikipedia URL"] == "" for row in rows))
            self.assertEqual(list((dataset / "wikitext").iterdir()), [])

    def test_disambiguation_page_is_rejected(self):
        with patch.object(Command, "api_request", return_value={
            "query": {"pages": [{"title": "Nashville", "pageprops": {"disambiguation": ""}}]},
        }):
            with self.assertRaisesMessage(CommandError, "disambiguation page"):
                Command().fetch_page(1)

    def test_subtitle_typo_falls_back_to_main_title_search(self):
        page = {"title": "Jeanne Dielman, 23 quai du Commerce, 1080 Bruxelles"}
        with patch.object(Command, "api_request", side_effect=[
            {"query": {"pages": []}},
            {"query": {"pages": []}},
            {"query": {"pages": [{"pageid": 2, "index": 1, "title": page["title"], "description": "1975 film"}]}},
            {"query": {"pages": [page]}},
        ]) as api:
            self.assertEqual(Command().find_article("Jeanne Dielman, 32 Quai des Commerce", "1975"), page)
        self.assertEqual(api.call_args_list[0].kwargs["gsrsearch"], "Jeanne Dielman, 32 Quai des Commerce 1975 film")
        self.assertEqual(api.call_args_list[2].kwargs["gsrsearch"], "Jeanne Dielman 1975 film")

    def test_uses_api_spelling_suggestion(self):
        page = {"title": "American Graffiti"}
        with patch.object(Command, "api_request", side_effect=[
            {"query": {"searchinfo": {"suggestion": "american graffiti 1973 film"}, "pages": [
                {"pageid": 1, "index": 1, "title": "Graffiti", "description": "Drawings and paintings on walls"},
            ]}},
            {"query": {"pages": [{"pageid": 2, "index": 1, "title": page["title"], "description": "1973 film by George Lucas"}]}},
            {"query": {"pages": [page]}},
        ]) as api:
            self.assertEqual(Command().find_article("American Graffitti", "1973"), page)
        self.assertEqual(api.call_args_list[1].kwargs["gsrsearch"], "american graffiti 1973 film")
        self.assertEqual(api.call_args_list[2].kwargs["pageids"], 2)

    def test_source_year_mismatch_searches_without_year(self):
        page = {"title": "Badlands (film)"}
        with patch.object(Command, "api_request", side_effect=[
            {"query": {"pages": [{"title": "Annette Badland", "index": 1, "description": "British actress (born 1950)"}]}},
            {"query": {"pages": [{"pageid": 2, "index": 1, "title": page["title"], "description": "1973 film by Terrence Malick"}]}},
            {"query": {"pages": [page]}},
        ]) as api:
            self.assertEqual(Command(stderr=StringIO()).find_article("Badlands", "1971"), page)
        self.assertEqual(api.call_args_list[1].kwargs["gsrsearch"], "Badlands film")

    def test_year_in_api_title_is_sufficient(self):
        page = {"title": "Night Moves (1975 film)"}
        with patch.object(Command, "api_request", side_effect=[
            {"query": {"pages": [{"pageid": 2, "index": 1, "title": page["title"], "description": "American thriller film by Arthur Penn"}]}},
            {"query": {"pages": [page]}},
        ]):
            self.assertEqual(Command().find_article("Night Moves", "1975"), page)

    def test_long_title_can_use_original_prefix_as_search_query(self):
        page = {"title": "The Bitter Tears of Petra von Kant"}
        with patch.object(Command, "api_request", side_effect=[
            {"query": {"pages": []}},
            {"query": {"pages": []}},
            {"query": {"pages": [{"pageid": 2, "index": 1, "title": page["title"], "description": "1972 film by Rainer Werner Fassbinder"}]}},
            {"query": {"pages": [page]}},
        ]) as api:
            self.assertEqual(Command().find_article("The Bitter Tears of Petra van Kant", "1972"), page)
        self.assertEqual(api.call_args_list[2].kwargs["gsrsearch"], "The Bitter Tears of Petra 1972 film")

    def test_rate_limit_respects_retry_after(self):
        error = HTTPError("https://en.wikipedia.org/w/api.php", 429, "Too Many Requests", {"Retry-After": "45"}, None)
        response = BytesIO(json.dumps({"query": {"search": []}}).encode())
        module = "movies.management.commands.import_wikitext"
        with patch(f"{module}.urlopen", side_effect=[error, response]), patch(f"{module}.time.sleep") as sleep:
            self.assertEqual(Command(stderr=StringIO()).api_request(list="search"), {"query": {"search": []}})
        sleep.assert_any_call(45)

    def test_interruption_preserves_previously_downloaded_later_rows(self):
        with TemporaryDirectory() as directory, self.settings(BASE_DIR=Path(directory)):
            dataset = Path(directory) / "movies" / "dataset"
            output = dataset / "wikitext"
            output.mkdir(parents=True)
            movies = [
                {"rolling stone rank": "001", "year": "1974", "movie title": "The Godfather Part II"},
                {"rolling stone rank": "002", "year": "1974", "movie title": "Blazing Saddles"},
                {"rolling stone rank": "003", "year": "1978", "movie title": "Killer of Sheep"},
            ]
            command = Command()
            saved = {
                **movies[2], "Wikipedia page title": "Killer of Sheep",
                "Wikipedia URL": "https://en.wikipedia.org/wiki/Killer_of_Sheep",
            }
            (output / command.article_filename(saved)).write_text("raw wikitext")
            report = dataset / "wikitext_download_report.csv"
            command.write_report(report, [saved])
            with patch.object(Command, "read_titles", return_value=movies), patch.object(
                Command, "find_article", side_effect=[CommandError("No match"), KeyboardInterrupt],
            ):
                with self.assertRaises(KeyboardInterrupt):
                    call_command("import_wikitext", stdout=StringIO(), stderr=StringIO())
            self.assertEqual(command.read_report(report)["003"], saved)
            self.assertFalse(report.with_suffix(".tmp").exists())
