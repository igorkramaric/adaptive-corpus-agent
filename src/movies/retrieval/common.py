"""Shared query embedding and validation for movie retrieval backends."""

import math
from dataclasses import dataclass
from functools import lru_cache
from threading import Lock

from asgiref.sync import sync_to_async

from movies.dataset_pipeline.ingestion import load_encoder


DEFAULT_MAX_DISTANCE = 0.5
MAX_RESULTS = 100
encoder_lock = Lock()


@dataclass
class MovieSearchResult:
    movie: str
    year: int
    section: str
    subsection: str
    distance: float
    text: str


@lru_cache(maxsize=1)
def search_encoder():
    return load_encoder()


def encode_query(query):
    # Share one model per process; keep loading and inference off the event loop.
    with encoder_lock:
        return search_encoder().encode(
            query, normalize_embeddings=True, show_progress_bar=False,
        ).tolist()


async def validated_query_embedding(query, movie_title, max_distance, limit):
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
    return movie_title, embedding
