from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import BaseModel

from movies.retrieval.search import search_chunks


mcp = FastMCP("movies", log_level="WARNING")


class MovieSearchResult(BaseModel):
    movie: str
    year: int
    section: str
    subsection: str
    distance: float
    text: str


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False))
async def search_movies(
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
