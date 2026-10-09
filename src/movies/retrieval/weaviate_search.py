"""Weaviate retrieval for the movie corpus."""

from asgiref.sync import sync_to_async
from weaviate.classes.query import Filter, MetadataQuery

from movies.retrieval.common import (
    DEFAULT_MAX_DISTANCE,
    MAX_RESULTS,
    MovieSearchResult,
    validated_query_embedding,
)
from movies.weaviate import MOVIE_CHUNK_COLLECTION, weaviate_client


HYBRID_ALPHA = 0.5


async def search(query, movie_title=None, max_distance=DEFAULT_MAX_DISTANCE, limit=MAX_RESULTS):
    movie_title, embedding = await validated_query_embedding(
        query, movie_title, max_distance, limit,
    )
    return await sync_to_async(_search, thread_sensitive=False)(
        query.strip(), embedding, movie_title, max_distance, limit,
    )


def _search(query, embedding, movie_title, max_distance, limit):
    filters = None
    if movie_title is not None:
        filters = Filter.by_property("movie_title").equal(movie_title)

    with weaviate_client() as client:
        collection = client.collections.use(MOVIE_CHUNK_COLLECTION)
        response = collection.query.hybrid(
            query=query,
            vector=embedding,
            alpha=HYBRID_ALPHA,
            max_vector_distance=max_distance,
            limit=limit,
            filters=filters,
            return_metadata=MetadataQuery(score=True),
        )
    return [
        MovieSearchResult(
            movie=object_.properties["movie_title"],
            year=object_.properties["year"],
            section=object_.properties["section"],
            subsection=object_.properties["subsection"],
            distance=object_.metadata.score,
            text=object_.properties["text"],
        )
        for object_ in response.objects
    ]
