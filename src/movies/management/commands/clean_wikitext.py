import json
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from movies.dataset_pipeline.wikitext_parser import parse_file


class Command(BaseCommand):
    help = "Convert one wikitext file, or all downloaded files, to structured JSON."

    def add_arguments(self, parser):
        parser.add_argument("source", nargs="?", type=Path, help="Source .txt file; omit to process all downloads.")

    def handle(self, *args, **options):
        dataset = settings.BASE_DIR / "movies" / "dataset"
        source = options["source"]
        files = [source] if source else sorted((dataset / "wikitext").glob("*.txt"))
        if not files:
            raise CommandError("No wikitext files found in dataset/wikitext.")
        for path in files:
            if not path.is_file() or path.suffix.lower() != ".txt":
                raise CommandError(f"Expected a wikitext .txt file: {path}")

        output_dir = dataset / "wikitext_clean"
        output_dir.mkdir(parents=True, exist_ok=True)
        for path in files:
            try:
                document = parse_file(path)
                output = output_dir / f"{path.stem}.json"
                output.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            except (OSError, UnicodeError) as exc:
                raise CommandError(f"Could not process {path}: {exc}") from exc
            self.stdout.write(f"Wrote {output}")
        self.stdout.write(self.style.SUCCESS(f"Cleaned {len(files)} article(s)."))
