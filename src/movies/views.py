import math
from functools import lru_cache
from threading import Lock

from asgiref.sync import sync_to_async
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET
from pgvector.django import CosineDistance

from movies.ingestion import load_encoder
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


@require_GET
def playground(request):
    return render(request, "movies/search.html", {"default_max_distance": DEFAULT_MAX_DISTANCE})


@require_GET
async def search(request):
    query = request.GET.get("q", "").strip()
    if not query:
        return JsonResponse({"error": "Enter a search query."}, status=400)
    try:
        threshold = float(request.GET.get("max_distance") or DEFAULT_MAX_DISTANCE)
    except ValueError:
        return JsonResponse({"error": "Max cosine distance must be a number between 0 and 2."}, status=400)
    if not math.isfinite(threshold) or not 0 <= threshold <= 2:
        return JsonResponse({"error": "Max cosine distance must be a number between 0 and 2."}, status=400)

    embedding = await sync_to_async(encode_query, thread_sensitive=False)(query)
    matches = (
        ParagraphChunk.objects.select_related("movie")
        .defer("embedding")
        .annotate(distance=CosineDistance("embedding", embedding))
        .filter(distance__lt=threshold)
        .order_by("distance", "pk")
    )
    total_count = await matches.acount()
    results = [
        {
            "id": chunk.pk,
            "movie": {"title": chunk.movie.title, "year": chunk.movie.year},
            "section": chunk.section,
            "subsection": chunk.subsection,
            "distance": chunk.distance,
            "text": chunk.text,
        }
        async for chunk in matches[:MAX_RESULTS]
    ]
    return JsonResponse({"count": len(results), "total_count": total_count, "results": results})
