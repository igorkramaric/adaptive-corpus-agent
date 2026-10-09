"""pgvector retrieval for the movie corpus."""

from pgvector.django import CosineDistance

from movies.models import ParagraphChunk
from movies.retrieval.common import (
    DEFAULT_MAX_DISTANCE,
    MAX_RESULTS,
    MovieSearchResult,
    validated_query_embedding,
)


async def search_chunks(query, movie_title=None, max_distance=DEFAULT_MAX_DISTANCE, limit=MAX_RESULTS):
    movie_title, embedding = await validated_query_embedding(
        query, movie_title, max_distance, limit,
    )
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


async def search(query, movie_title=None, max_distance=DEFAULT_MAX_DISTANCE, limit=MAX_RESULTS):
    _, chunks = await search_chunks(query, movie_title, max_distance, limit)
    return [
        MovieSearchResult(
            movie=chunk.movie.title,
            year=chunk.movie.year,
            section=chunk.section,
            subsection=chunk.subsection,
            distance=chunk.distance,
            text=chunk.text,
        )
        for chunk in chunks
    ]
