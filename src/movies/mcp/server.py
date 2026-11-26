from contextlib import asynccontextmanager

from asgiref.sync import sync_to_async
from django.db import connections
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import BaseModel

from movies.retrieval.pgvector_search import search as search_pgvector
from movies.retrieval.weaviate_search import search as search_weaviate


@asynccontextmanager
async def django_lifespan(_server):
    try:
        yield {}
    finally:
        # Django's async ORM uses this executor for its synchronous DB work.
        await sync_to_async(connections.close_all, thread_sensitive=True)()


mcp = FastMCP("movies", log_level="WARNING", lifespan=django_lifespan)


class MovieSearchResult(BaseModel):
    movie: str
    year: int
    section: str
    subsection: str
    distance: float
    text: str


def as_tool_results(results):
    return [MovieSearchResult(**result.__dict__) for result in results]


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False))
async def search_movies_pgvector(
    query: str,
    movie_title: str | None = None,
    max_distance: float = 0.5,
    limit: int = 10,
) -> list[MovieSearchResult]:
    """Find Wikipedia passages about 1970s movies in the local movie corpus.

    Use this for questions about plots, actors, production, reception, or other
    movie facts. Write a natural-language query, e.g. "main actors in Jaws".
    Optionally supply movie_title to restrict results to an exact movie title
    (case-insensitive). This title is also included in the query embedding.
    Omit it to search across movies and include movie names in the query.

    max_distance must be between 0 and 2 (default 0.5); only passages strictly
    below it qualify. Lower cosine distance means a closer semantic match.
    limit must be a positive integer (default 10). Results are ordered by
    ascending distance and contain the movie, year, section, subsection, and
    original passage text. An absent subsection is an empty string. An empty
    result list means no passages matched these filters. This retrieves source
    passages; it does not generate answers or search the web.
    """
    return as_tool_results(await search_pgvector(query, movie_title, max_distance, limit))


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False))
async def search_movies_weaviate(
    query: str,
    movie_title: str | None = None,
    max_distance: float = 0.5,
    limit: int = 10,
) -> list[MovieSearchResult]:
    """Find movie passages using Weaviate and the stored MiniLM vectors.

    Inputs and outputs match search_movies_pgvector. The distance field contains
    Weaviate's hybrid relevance score, where higher values are more relevant.
    """
    return as_tool_results(await search_weaviate(query, movie_title, max_distance, limit))


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False))
async def search_movies(
    query: str,
    movie_title: str | None = None,
    max_distance: float = 0.5,
    limit: int = 10,
) -> list[MovieSearchResult]:
    """Find movie passages with the existing pgvector retrieval backend.

    This preserves the tool name used by the current movie agent. Use
    search_movies_pgvector or search_movies_weaviate to compare backends.
    """
    # return as_tool_results(await search_pgvector(query, movie_title, max_distance, limit))
    return as_tool_results(await search_movies_pgvector(query, movie_title, max_distance, limit))
