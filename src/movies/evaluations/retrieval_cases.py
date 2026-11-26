"""Shared types for labeled movie retrieval evaluations."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Evidence:
    title: str
    year: int
    passages: tuple[str, ...]


@dataclass(frozen=True)
class RetrievalCase:
    id: str
    query: str
    evidence: tuple[Evidence, ...]
    required_titles: int = 1
