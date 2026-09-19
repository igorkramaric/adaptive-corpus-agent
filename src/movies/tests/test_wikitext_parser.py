import json
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from django.core.management import call_command
from django.core.management.base import CommandError
from django.test import SimpleTestCase

from movies.dataset_pipeline.wikitext_parser import parse_file, parse_wikitext


class WikitextParserTests(SimpleTestCase):
    def test_plot_has_direct_paragraphs_and_preserves_soft_line_breaks(self):
        result = parse_wikitext("==Plot==\nFirst sentence.\nSame paragraph.\n\nSecond paragraph.", "Jaws")
        self.assertEqual(result, {
            "title": "Jaws", "sections": [{
                "title": "Plot", "paragraphs": ["First sentence. Same paragraph.", "Second paragraph."],
                "subsections": [],
            }],
        })

    def test_production_has_direct_text_and_separate_subsections(self):
        result = parse_wikitext(
            "==Production==\nOverview.\n\n===Development===\nFirst.\n\nSecond.\n"
            "===Writing===\nWriting text.\n===Casting===\nCasting text.\n"
            "===Filming===\nFilming text.\n==Music==\nMusic text.", "Jaws",
        )
        production, music = result["sections"]
        self.assertEqual(production["paragraphs"], ["Overview."])
        self.assertEqual(production["subsections"], [
            {"title": "Development", "paragraphs": ["First.", "Second."]},
            {"title": "Writing", "paragraphs": ["Writing text."]},
            {"title": "Casting", "paragraphs": ["Casting text."]},
            {"title": "Filming", "paragraphs": ["Filming text."]},
        ])
        self.assertEqual(music["paragraphs"], ["Music text."])

    def test_links_formatting_and_entities_preserve_readable_text(self):
        result = parse_wikitext(
            "==Plot==\n[[New England]] and [[Jaws (novel)|the novel]]; "
            "''italic'' and '''bold''', <span>visible</span> &amp; "
            "[https://example.org a label].", "Jaws",
        )
        self.assertEqual(result["sections"][0]["paragraphs"], [
            "New England and the novel; italic and bold, visible & a label.",
        ])

    def test_references_are_removed_before_splitting_paragraphs(self):
        result = parse_wikitext(
            '==Plot==\nBody<ref name="a">Citation.\n\n{{cite web|title=Hidden}}</ref> text.'
            '<ref name="a"/>\n\nNext.<references><ref>Another citation.</ref></references>', "Jaws",
        )
        self.assertEqual(result["sections"][0]["paragraphs"], ["Body text.", "Next."])

    def test_nested_templates_and_comments_are_removed(self):
        result = parse_wikitext(
            "{{Infobox film|name=Hidden|nested={{Other|value}}}}\n"
            "==Plot==\nBody{{citation needed}} text<!-- hidden\n\n==Fake heading== -->.\n\n"
            "{{quote|Entire template is excluded}}\n\nNext.", "Jaws",
        )
        self.assertEqual(result["sections"], [{
            "title": "Plot", "paragraphs": ["Body text.", "Next."], "subsections": [],
        }])

    def test_images_galleries_and_categories_are_removed(self):
        result = parse_wikitext(
            "==Production==\n[[File:Shark.jpg|thumb|Caption with [[Link]]]]\n"
            "[[Image:Boat.jpg|alt=Hidden|Caption]]\nBody.\n\n"
            "<gallery>File:Shark.jpg|More captions</gallery>\n[[Category:1975 films]]", "Jaws",
        )
        self.assertEqual(result["sections"][0]["paragraphs"], ["Body."])

    def test_wiki_and_html_tables_are_removed_with_contents(self):
        result = parse_wikitext(
            '==Reception==\nBefore.\n{| class="wikitable"\n! Award !! Result\n'
            '|-\n| [[Hidden]] || Won<ref>Citation</ref>\n|}\nAfter.\n\n'
            '<table><tr><td>Hidden too</td></tr></table>\nLast.', "Jaws",
        )
        self.assertEqual(result["sections"][0]["paragraphs"], ["Before.", "After.", "Last."])

    def test_lead_deeper_headings_and_empty_sections(self):
        result = parse_wikitext(
            "Lead.\n==Production==\n===Filming===\nAt sea.\n"
            "====Location====\nOn location.\n==References==\n{{reflist}}", "Jaws",
        )
        self.assertEqual(result["sections"][0]["paragraphs"], ["Lead."])
        self.assertEqual(result["sections"][1]["subsections"], [
            {"title": "Filming", "paragraphs": ["At sea."]},
            {"title": "Location", "paragraphs": ["On location."]},
        ])
        self.assertEqual(result["sections"][2], {"title": "References", "paragraphs": [], "subsections": []})

    def test_html_paragraphs_and_list_items_do_not_merge(self):
        result = parse_wikitext("<p>First.</p><p>Second.</p>\n* One\n* Two", "Jaws")
        self.assertEqual(result["sections"][0]["paragraphs"], ["First.", "Second.", "One", "Two"])

    def test_file_title_and_single_or_all_command_modes_leave_raw_files_unchanged(self):
        with TemporaryDirectory() as directory, self.settings(BASE_DIR=Path(directory)):
            dataset = Path(directory) / "movies" / "dataset"
            raw = dataset / "wikitext"
            raw.mkdir(parents=True)
            jaws = raw / "008_1975_Jaws.txt"
            alien = raw / "011_1979_Alien.txt"
            originals = {jaws: b"==Plot==\r\nA shark.\r\n\r\nMore text.", alien: b"==Plot==\nAn alien."}
            for path, content in originals.items():
                path.write_bytes(content)
            self.assertEqual(parse_file(jaws)["title"], "Jaws")
            call_command("clean_wikitext", str(jaws), stdout=StringIO())
            output = dataset / "wikitext_clean"
            self.assertEqual(sorted(path.name for path in output.iterdir()), ["008_1975_Jaws.json"])
            # A second run overwrites output and also processes the other file.
            (output / "008_1975_Jaws.json").write_text("old output")
            call_command("clean_wikitext", stdout=StringIO())
            self.assertEqual(len(list(output.glob("*.json"))), 2)
            self.assertEqual(json.loads((output / "008_1975_Jaws.json").read_text()), parse_file(jaws))
            for path, content in originals.items():
                self.assertEqual(path.read_bytes(), content)

    def test_command_reports_missing_input(self):
        with TemporaryDirectory() as directory, self.settings(BASE_DIR=Path(directory)):
            with self.assertRaisesMessage(CommandError, "No wikitext files found"):
                call_command("clean_wikitext", stdout=StringIO())
            with self.assertRaisesMessage(CommandError, "Expected a wikitext .txt file"):
                call_command("clean_wikitext", str(Path(directory) / "missing.txt"), stdout=StringIO())
