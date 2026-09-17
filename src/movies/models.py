from django.db import models
from pgvector.django import VectorField


class Movie(models.Model):
    title = models.CharField(max_length=255)
    year = models.PositiveSmallIntegerField()

    wikipedia_title = models.CharField(max_length=255, blank=True)
    wikipedia_url = models.URLField(blank=True)

    rank = models.PositiveSmallIntegerField(null=True, blank=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=["title", "year"], name="movie_title_year_unique"),
        ]


class ParagraphChunk(models.Model):
    movie = models.ForeignKey(
        Movie,
        on_delete=models.CASCADE,
        related_name="chunks",
    )

    section = models.CharField(max_length=200, blank=True)
    subsection = models.CharField(max_length=200, blank=True)

    text = models.TextField()
    order = models.PositiveIntegerField()

    embedding = VectorField(dimensions=384)

    class Meta:
        ordering = ["movie_id", "order"]
        constraints = [
            models.UniqueConstraint(fields=["movie", "order"], name="chunk_movie_order_unique"),
        ]
