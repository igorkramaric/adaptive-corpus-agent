from django.db import models
from pgvector.django import VectorField


class Movie(models.Model):
    title = models.CharField(max_length=255)
    year = models.PositiveSmallIntegerField()

    wikipedia_title = models.CharField(max_length=255)
    wikipedia_url = models.URLField()

    rank = models.PositiveSmallIntegerField(null=True, blank=True)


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
