import csv
import json
import re
from html import unescape
from urllib.error import URLError
from urllib.request import Request, urlopen

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError


SOURCE_URL = (
    "https://www.rollingstone.com/tv-movies/tv-movie-lists/"
    "100-best-movies-of-the-1970s-1234675927/mean-streets-2-1234707616/"
)


class Command(BaseCommand):
    help = "Download Rolling Stone's 100 best 1970s movie titles to movies/dataset/titles.csv."

    def handle(self, *args, **options):
        movies = self.fetch_movies()
        output_path = settings.BASE_DIR / "movies" / "dataset" / "titles.csv"
        self.write_csv(movies, output_path)
        self.stdout.write(self.style.SUCCESS(f"Wrote {len(movies)} movies to {output_path}"))

    def fetch_movies(self):
        movies = {}
        visited = set()
        url = SOURCE_URL

        while url and url not in visited:
            visited.add(url)
            gallery = self.fetch_gallery(url)
            try:
                for movie in gallery["gallery"]:
                    rank, year, title = self.parse_movie(movie)
                    movies[rank] = (year, title)

                # The supplied URL is on the last page; walk back to rank 100.
                url = gallery["previousPageLink"]
            except (KeyError, TypeError, ValueError) as exc:
                raise CommandError("Could not parse Rolling Stone's movie data.") from exc

        if set(movies) != set(range(1, 101)):
            raise CommandError(
                f"Expected ranks 1–100, found {len(movies)} movies. CSV was not changed."
            )
        return movies

    def fetch_gallery(self, url):
        request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urlopen(request, timeout=30) as response:
                html = response.read().decode("utf-8")
        except (URLError, TimeoutError) as exc:
            raise CommandError(f"Could not download {url}: {exc}") from exc

        # The gallery's embedded JSON includes the published ranks.
        match = re.search(r"var\s+pmcGalleryExports\s*=\s*", html)
        if not match:
            raise CommandError("Rolling Stone's movie gallery was not found.")

        try:
            gallery, _ = json.JSONDecoder().raw_decode(html[match.end():])
        except ValueError as exc:
            raise CommandError("Could not parse Rolling Stone's movie data.") from exc
        return gallery

    def parse_movie(self, movie):
        rank = int(movie["positionDisplay"])
        title = unescape(movie["title"]).strip()
        match = re.fullmatch(r"‘(.+)’\s+\((197\d)\)", title)
        if not match:
            raise CommandError(f"Unexpected movie title: {title}")
        title, year = match.groups()
        return rank, year, title

    def write_csv(self, movies, output_path):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["rolling stone rank", "year", "movie title"])
            for rank, (year, title) in sorted(movies.items()):
                writer.writerow([f"{rank:03d}", year, title])
