"""Small hand-labeled examples for checking the judge without running retrieval."""

from dataclasses import dataclass

from movies.evaluations.entity_retrieval_cases import ENTITY_RETRIEVAL_CASES
from movies.evaluations.retrieval_cases import RetrievalCase
from movies.retrieval.common import MovieSearchResult


def case(id):
    return next(case for case in ENTITY_RETRIEVAL_CASES if case.id == id)


def passage(movie, year, text):
    return MovieSearchResult(movie, year, "", "", 0.0, text)


@dataclass(frozen=True)
class ValidationExample:
    name: str
    case: RetrievalCase
    passages: tuple[MovieSearchResult, ...]
    relevant_ranks: tuple[int, ...]
    supported_facts: tuple[int, ...]


VALIDATION_EXAMPLES = (
    ValidationExample("paraphrase", case("entity_dog_day_writer"), (
        passage("Dog Day Afternoon", 1975, "The film's scriptwriting credit belongs to Frank Pierson."),
    ), (1,), (1,)),
    ValidationExample("relevant_without_fact", case("entity_dog_day_writer"), (
        passage("Dog Day Afternoon", 1975, "Producer Martin Bregman hired a screenwriter after obtaining the rights to the magazine article. The account does not name the writer."),
    ), (1,), ()),
    ValidationExample("wrong_film_credit", case("entity_chinatown_writer"), (
        passage("Chinatown", 1974, "Robert Towne returned to write the screenplay for the sequel The Two Jakes."),
    ), (), ()),
    ValidationExample("partial_exhaustive_set", case("entity_lumet_directed"), (
        passage("Network", 1976, "Sidney Lumet was the director of Network."),
    ), (1,), (2,)),
    ValidationExample("duplicate_evidence", case("entity_lumet_directed"), (
        passage("Network", 1976, "Sidney Lumet directed the film."),
        passage("Network", 1976, "Network was directed by Sidney Lumet."),
    ), (1, 2), (2,)),
    ValidationExample("missing_multi_hop_link", case("entity_han_solo_to_apocalypse"), (
        passage("Apocalypse Now", 1979, "Harrison Ford plays Colonel G. Lucas."),
    ), (1,), (2,)),
)
