from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET

from movies.retrieval.common import DEFAULT_MAX_DISTANCE
from movies.retrieval.pgvector_search import search_chunks


@require_GET
def playground(request):
    return render(request, "movies/search.html", {"default_max_distance": DEFAULT_MAX_DISTANCE})


@require_GET
async def api_search(request):
    try:
        threshold = float(request.GET.get("max_distance") or DEFAULT_MAX_DISTANCE)
    except ValueError:
        return JsonResponse({"error": "Max cosine distance must be a number between 0 and 2."}, status=400)
    try:
        total_count, chunks = await search_chunks(request.GET.get("q", ""), max_distance=threshold)
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    results = [
        {
            "id": chunk.pk,
            "movie": {"title": chunk.movie.title, "year": chunk.movie.year},
            "section": chunk.section,
            "subsection": chunk.subsection,
            "distance": chunk.distance,
            "text": chunk.text,
        }
        for chunk in chunks
    ]
    return JsonResponse({"count": len(results), "total_count": total_count, "results": results})
