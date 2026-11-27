"""Backend-independent reference facts for movie retrieval."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalCase:
    id: str
    query: str
    facts: tuple[str, ...]
    # For "find any N" questions, each fact is one independently valid answer.
    required_facts: int | None = None

    @property
    def target(self):
        return len(self.facts) if self.required_facts is None else self.required_facts
