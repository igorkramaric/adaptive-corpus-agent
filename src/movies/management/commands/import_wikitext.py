import csv
import json
import re
import time
import unicodedata
from difflib import SequenceMatcher
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError


API_URL = "https://en.wikipedia.org/w/api.php"
TITLE_FIELDS = ["rolling stone rank", "year", "movie title"]
REPORT_FIELDS = TITLE_FIELDS + ["Wikipedia page title", "Wikipedia URL"]


class Command(BaseCommand):
    help = "Download raw Wikipedia wikitext for the movies in dataset/titles.csv."

    def handle(self, *args, **options):
        dataset = settings.BASE_DIR / "movies" / "dataset"
        movies = self.read_titles(dataset / "titles.csv")
        output_dir = dataset / "wikitext"
        output_dir.mkdir(parents=True, exist_ok=True)
        report_path = dataset / "wikitext_download_report.csv"
        previous = self.read_report(report_path)
        failures = 0

        rows = {movie["rolling stone rank"]: dict(movie) for movie in movies}
        for movie in movies:
            rank = movie["rolling stone rank"]
            saved = previous.get(rank, {})
            path = output_dir / self.article_filename(movie)
            if (
                all(saved.get(field) == movie[field] for field in TITLE_FIELDS)
                and saved.get("Wikipedia page title") and saved.get("Wikipedia URL")
                and path.is_file() and path.stat().st_size
            ):
                rows[rank] = saved

        for movie in movies:
            row = rows[movie["rolling stone rank"]]
            if row.get("Wikipedia URL"):
                continue
            try:
                page = self.find_article(movie["movie title"], movie["year"])
                wikitext = self.get_wikitext(page)
                path = output_dir / self.article_filename(movie)
                path.write_text(wikitext, encoding="utf-8", newline="")
                row["Wikipedia page title"] = page["title"]
                row["Wikipedia URL"] = page["fullurl"]
                self.stdout.write(
                    f"{movie['rolling stone rank']} {movie['movie title']} -> {page['title']}"
                )
            except (CommandError, OSError) as exc:
                failures += 1
                self.stderr.write(f"{movie['rolling stone rank']} {movie['movie title']}: {exc}")
            self.write_report(report_path, rows.values())

        self.write_report(report_path, rows.values())

        if failures:
            raise CommandError(
                f"{failures} downloads failed; their Wikipedia fields are blank in {report_path}."
            )
        self.stdout.write(self.style.SUCCESS(f"Dataset contains {len(movies)} articles. Report: {report_path}"))

    def write_report(self, path, rows):
        temporary_path = path.with_suffix(".tmp")
        with temporary_path.open("w", encoding="utf-8", newline="") as report:
            writer = csv.DictWriter(report, fieldnames=REPORT_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        temporary_path.replace(path)

    def read_report(self, path):
        if not path.exists():
            return {}
        with path.open(encoding="utf-8", newline="") as report:
            return {row["rolling stone rank"]: row for row in csv.DictReader(report)}

    def read_titles(self, path):
        try:
            with path.open(encoding="utf-8", newline="") as source:
                reader = csv.DictReader(source)
                if reader.fieldnames != TITLE_FIELDS:
                    raise CommandError(f"Unexpected columns in {path}.")
                movies = list(reader)
            for movie in movies:
                movie["rolling stone rank"] = f"{int(movie['rolling stone rank']):03d}"
                if not movie["movie title"] or not re.fullmatch(r"197\d", movie["year"]):
                    raise ValueError("Expected a movie title and a 1970s release year.")
            if not movies:
                raise ValueError("No movie titles found.")
            return sorted(movies, key=lambda movie: int(movie["rolling stone rank"]))
        except (OSError, TypeError, ValueError) as exc:
            raise CommandError(f"Could not read {path}: {exc}") from exc

    def api_request(self, **params):
        params = {"action": "query", "format": "json", "formatversion": 2, **params}
        request = Request(
            f"{API_URL}?{urlencode(params)}",
            headers={"User-Agent": "AgentLabMovieDataset/1.0 (movie research; Python urllib)"},
        )
        for attempt in range(3):
            try:
                time.sleep(0.5)
                with urlopen(request, timeout=30) as response:
                    data = json.load(response)
                if "error" in data:
                    raise CommandError(f"Wikipedia API error: {data['error']}")
                return data
            except (URLError, TimeoutError) as exc:
                retryable = not isinstance(exc, HTTPError) or exc.code in (429, 500, 502, 503, 504)
                if attempt == 2 or not retryable:
                    raise CommandError(f"Wikipedia request failed: {exc}") from exc
                delay = 5 * 2 ** attempt
                if isinstance(exc, HTTPError):
                    retry_after = exc.headers.get("Retry-After", "")
                    if retry_after.isdigit():
                        delay = max(delay, int(retry_after))
                self.stderr.write(f"Wikipedia request failed; retrying in {delay} seconds.")
                time.sleep(delay)
            except ValueError as exc:
                raise CommandError("Wikipedia returned invalid JSON.") from exc

    def find_article(self, title, year):
        queries = [(f"{title} {year} film", title), (f"{title} film", title)]
        main_title = re.split(r"[:,]", title, maxsplit=1)[0]
        if main_title != title:
            queries.append((f"{main_title} {year} film", main_title))
        words = title.split()
        if len(words) > 5:
            queries.append((f"{' '.join(words[:5])} {year} film", title))
        visited = set()
        used_suggestion = False
        while queries and len(visited) < 6:
            query, search_title = queries.pop(0)
            if query in visited:
                continue
            visited.add(query)
            result = self.search_articles(query)
            candidates = sorted(
                (page for page in result.get("pages", [])
                 if self.is_movie_match(page, search_title)),
                key=lambda page: page["index"],
            )
            matching_year = [
                page for page in candidates
                if year in page["title"] + " " + page["description"]
            ]
            # Some Rolling Stone years differ from Wikipedia; accept only a
            # matching title for another 1970s film, never a person or a list.
            candidates = matching_year or [
                page for page in candidates
                if re.search(r"\b197\d\b", page["title"] + " " + page["description"])
                and self.normalize_title(page["title"]) == self.normalize_title(search_title)
            ]
            if candidates:
                page = candidates[0]
                if not matching_year:
                    self.stderr.write(f"Year differs for {title}: {page['description']}; keeping CSV year {year}.")
                return self.fetch_page(page["pageid"])

            info = result.get("searchinfo", {})
            suggestion = info.get("suggestion") or info.get("rewrittenquery")
            if suggestion and not used_suggestion:
                used_suggestion = True
                # Keep the supplied year if Wikipedia rewrites it along with spelling.
                suggestion = re.sub(r"\b\d{4} film$", f"{year} film", suggestion)
                suggested_title = re.sub(r"(?: \d{4})? film$", "", suggestion)
                queries.insert(0, (suggestion, suggested_title))
        raise CommandError(f"No matching Wikipedia film article for {title} ({year}).")

    def search_articles(self, query):
        data = self.api_request(
            generator="search", gsrsearch=query, gsrnamespace=0, gsrlimit=10,
            gsrinfo="suggestion|rewrittenquery", gsrenablerewrites=1,
            prop="info|description|pageprops", inprop="url", ppprop="disambiguation",
        )
        return data.get("query", {})

    def fetch_page(self, page_id):
        data = self.api_request(
            pageids=page_id, prop="revisions|info|pageprops",
            inprop="url", ppprop="disambiguation", redirects=1,
            rvprop="content", rvslots="main", rvlimit=1,
        )
        pages = data.get("query", {}).get("pages", [])
        if not pages or "missing" in pages[0]:
            raise CommandError("The selected Wikipedia page is missing.")
        page = pages[0]
        if "disambiguation" in page.get("pageprops", {}):
            raise CommandError(f"The selected page is a disambiguation page: {page['title']}.")
        return page

    def normalize_title(self, title):
        title = unicodedata.normalize("NFKD", title).casefold().replace("&", "and")
        title = re.sub(r"\s*\([^)]*film\)$", "", title)
        title = re.sub(r"^the\s+", "", title)
        return "".join(character for character in title if character.isalnum())

    def is_movie_match(self, page, title):
        if "disambiguation" in page.get("pageprops", {}):
            return False
        description = page["title"] + " " + page.get("description", "")
        if not re.search(r"\b(?:19|20)\d{2}\b.*\b(?:film|miniseries|documentary)\b", description, re.IGNORECASE):
            return False
        candidate = self.normalize_title(page["title"])
        title = self.normalize_title(title)
        return bool(candidate and title) and (
            candidate in title or title in candidate
            or SequenceMatcher(None, candidate, title).ratio() >= 0.85
        )

    def get_wikitext(self, page):
        try:
            slot = page["revisions"][0]["slots"]["main"]
            content = slot["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise CommandError(f"No readable wikitext for {page['title']}.") from exc
        if slot.get("contentmodel") != "wikitext" or not content:
            raise CommandError(f"No readable wikitext for {page['title']}.")
        return content

    def article_filename(self, movie):
        title = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", movie["movie title"])
        title = re.sub(r"\s+", "_", title).strip("._")
        return f"{movie['rolling stone rank']}_{movie['year']}_{title}.txt"
