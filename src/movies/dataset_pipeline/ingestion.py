"""Paragraph-local chunking and transactional ingestion of clean movie articles."""

import csv
import json
import math
import re
from pathlib import Path

from django.db import transaction
from langchain_text_splitters import RecursiveCharacterTextSplitter

from movies.models import Movie, ParagraphChunk


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSIONS = 384
EMBEDDING_BATCH_SIZE = 32
CHUNK_SIZE_TOKENS = 180
CHUNK_OVERLAP_TOKENS = 30


def load_encoder():
    # Import and load only when ingesting; tests can supply a small fake encoder.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL, local_files_only=True)


def read_download_report(path):
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as source:
        return {int(row["rolling stone rank"]): row for row in csv.DictReader(source)}


def movie_metadata(document, path, report):
    filename = re.match(r"^(\d{3})_(\d{4})_", path.stem)
    year = document.get("year", int(filename[2]) if filename else None)
    rank = document.get("rank", int(filename[1]) if filename else None)
    title = document["title"]
    if not isinstance(title, str) or not title.strip() or year is None:
        raise ValueError("A movie title and year are required (year may come from the filename).")
    metadata = {"title": title, "year": int(year), "rank": int(rank) if rank is not None else None}
    source = report.get(metadata["rank"], {})
    for field, column in [("wikipedia_title", "Wikipedia page title"), ("wikipedia_url", "Wikipedia URL")]:
        value = document.get(field) or source.get(column)
        if value:
            metadata[field] = value
    return metadata


def embedding_input(title, year, section, subsection, text):
    lines = [f"Movie: {title} ({year})"]
    if section:
        lines.append(f"Section: {section}")
    if subsection:
        lines.append(f"Subsection: {subsection}")
    return "\n".join(lines) + "\n\n" + text


def iter_paragraphs(document):
    for section in document["sections"]:
        title = section.get("title", "")
        for text in section.get("paragraphs", []):
            yield title, "", text
        for subsection in section.get("subsections", []):
            for text in subsection.get("paragraphs", []):
                yield title, subsection.get("title", ""), text


def chunk_document(document, metadata, tokenizer, max_sequence_length):
    def token_count(text):
        return len(tokenizer.encode(text, add_special_tokens=False))

    chunks = []
    for section, subsection, paragraph in iter_paragraphs(document):
        if not isinstance(paragraph, str):
            raise ValueError("Paragraphs must be strings.")
        if not paragraph.strip():
            continue
        if len(section) > 200 or len(subsection) > 200:
            raise ValueError("Section and subsection titles must be at most 200 characters.")
        prefix = embedding_input(metadata["title"], metadata["year"], section, subsection, "")
        # Reserve space for context and special tokens; never silently truncate body text.
        available = max_sequence_length - len(tokenizer.encode(prefix)) - 2
        size = min(CHUNK_SIZE_TOKENS, available)
        if size <= CHUNK_OVERLAP_TOKENS:
            raise ValueError("Movie/section metadata leaves too little room for chunk text.")
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=size,
            chunk_overlap=CHUNK_OVERLAP_TOKENS,
            length_function=token_count,
            separators=["\n\n", "\n", ". ", " ", ""],
            keep_separator="end",
        )
        # Calling split_text separately is what prevents crossing paragraph boundaries.
        for body in splitter.split_text(paragraph):
            chunks.append({"section": section, "subsection": subsection, "text": body, "order": len(chunks)})
    return chunks


def ingest_file(path, encoder, report):
    path = Path(path)
    document = json.loads(path.read_text(encoding="utf-8"))
    metadata = movie_metadata(document, path, report)
    chunks = chunk_document(document, metadata, encoder.tokenizer, encoder.max_seq_length)
    if not chunks:
        raise ValueError("The article has no nonempty paragraphs.")
    inputs = [
        embedding_input(metadata["title"], metadata["year"], chunk["section"], chunk["subsection"], chunk["text"])
        for chunk in chunks
    ]
    if any(len(encoder.tokenizer.encode(text)) > encoder.max_seq_length for text in inputs):
        raise ValueError("Enriched input exceeds the model token limit; reduce CHUNK_SIZE_TOKENS.")
    embeddings = encoder.encode(
        inputs, batch_size=EMBEDDING_BATCH_SIZE, normalize_embeddings=True, show_progress_bar=False,
    )
    if len(embeddings) != len(chunks) or any(
        len(vector) != EMBEDDING_DIMENSIONS or not all(math.isfinite(value) for value in vector)
        for vector in embeddings
    ):
        raise ValueError("Expected one finite 384-dimensional embedding per chunk.")

    # Finish inference before replacing rows so any failure leaves old data intact.
    with transaction.atomic():
        movie, created = Movie.objects.update_or_create(
            title=metadata["title"], year=metadata["year"],
            defaults={key: value for key, value in metadata.items() if key not in {"title", "year"}},
        )
        movie.chunks.all().delete()
        ParagraphChunk.objects.bulk_create([
            ParagraphChunk(movie=movie, embedding=vector, **chunk)
            for chunk, vector in zip(chunks, embeddings)
        ], batch_size=256)
    return movie, created, len(chunks)
