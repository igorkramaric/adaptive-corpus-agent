"""Shared vector retrieval for the web playground and MCP server."""

import math
from functools import lru_cache
from threading import Lock

from asgiref.sync import sync_to_async
from pgvector.django import CosineDistance

from movies.dataset_pipeline.ingestion import load_encoder
from movies.models import ParagraphChunk


DEFAULT_MAX_DISTANCE = 0.5
MAX_RESULTS = 100
encoder_lock = Lock()


@lru_cache(maxsize=1)
def search_encoder():
    return load_encoder()


def encode_query(query):
    # Share one model per process; keep loading and inference off the event loop.
    with encoder_lock:
        return search_encoder().encode(
            query, normalize_embeddings=True, show_progress_bar=False,
        ).tolist()


async def search_chunks(query, movie_title=None, max_distance=DEFAULT_MAX_DISTANCE, limit=MAX_RESULTS):
    query = query.strip()
    if not query:
        raise ValueError("Enter a search query.")
    if not math.isfinite(max_distance) or not 0 <= max_distance <= 2:
        raise ValueError("Max cosine distance must be a number between 0 and 2.")
    if not isinstance(limit, int) or limit < 1:
        raise ValueError("Limit must be a positive integer.")
    if movie_title is not None:
        movie_title = movie_title.strip()
        if not movie_title:
            raise ValueError("Movie title must not be blank when supplied.")

    # Stored vectors include the movie title; a filter alone adds no semantic context.
    embedding_query = f"Movie: {movie_title}\n\n{query}" if movie_title else query
    embedding = await sync_to_async(encode_query, thread_sensitive=False)(embedding_query)
    matches = (
        ParagraphChunk.objects.select_related("movie")
        .defer("embedding")
        .annotate(distance=CosineDistance("embedding", embedding))
        .filter(distance__lt=max_distance)
        .order_by("distance", "pk")
    )
    if movie_title is not None:
        matches = matches.filter(movie__title__iexact=movie_title)
    total_count = await matches.acount()
    return total_count, [chunk async for chunk in matches[:limit]]
