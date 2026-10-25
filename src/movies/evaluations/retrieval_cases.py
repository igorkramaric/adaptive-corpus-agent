"""Shared retrieval labels checked against the cleaned movie corpus."""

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


JAWS_SHARK = Evidence("Jaws", 1975, ("mechanical sharks often malfunctioned", "unreliable mechanical sharks"))
GRAIL_LOCATIONS = Evidence("Monty Python and the Holy Grail", 1975, ("Doune Castle", "Castle Stalker"))
COFFY_CAST = Evidence("Coffy", 1973, ("vigilante played by Pam Grier",))
HOSPITAL = Evidence("One Flew Over the Cuckoo’s Nest", 1975, (
    "Oregon State Hospital, an actual psychiatric hospital",
    "Oregon State Hospital, an actual mental hospital",
))
ALIEN_DESIGN = Evidence("Alien", 1979, ("designed by the Swiss artist H. R. Giger",))
GODFATHER = Evidence("The Godfather", 1972, ("directed by Francis Ford Coppola",))
GODFATHER_II = Evidence("The Godfather Part II", 1974, ("directed by Francis Ford Coppola",))
BADLANDS_CHASE = Evidence("Badlands", 1971, ("leads the police on a car chase",))
VANISHING_POINT_CHASE = Evidence("Vanishing Point", 1971, (
    "Kowalski is pursued by two motorcycle police",
    "during the police chase across Nevada",
))

RETRIEVAL_CASES = (
    RetrievalCase("jaws_filming", "What problems did they have while filming Jaws?", (JAWS_SHARK,)),
    RetrievalCase("jaws_prop", "Why did Spielberg have trouble with the shark prop in Jaws?", (JAWS_SHARK,)),
    RetrievalCase("jaws_malfunction", "Which film had unreliable mechanical sharks on set?", (JAWS_SHARK,)),
    RetrievalCase("grail_filming", "Where was Monty Python and the Holy Grail filmed?", (GRAIL_LOCATIONS,)),
    RetrievalCase("grail_locations", "What castles were used as locations for Monty Python and the Holy Grail?", (GRAIL_LOCATIONS,)),
    RetrievalCase("grail_scotland", "Which comedy was filmed at Doune Castle and Castle Stalker?", (GRAIL_LOCATIONS,)),
    RetrievalCase("coffy_star", "Who played the vigilante in Coffy?", (COFFY_CAST,)),
    RetrievalCase("coffy_lead", "Which movie stars Pam Grier as a vigilante taking revenge on a drug dealer?", (COFFY_CAST,)),
    RetrievalCase("cuckoos_nest_hospital", "What real hospital was used to film One Flew Over the Cuckoo's Nest?", (HOSPITAL,)),
    RetrievalCase("cuckoos_nest_location", "Which film was shot at an actual psychiatric hospital in Oregon?", (HOSPITAL,)),
    RetrievalCase("alien_design", "Who designed the alien creature and environments for Alien?", (ALIEN_DESIGN,)),
    RetrievalCase("giger_design", "Which movie used creature designs by the Swiss artist H. R. Giger?", (ALIEN_DESIGN,)),
    RetrievalCase("godfather_director", "Who directed The Godfather from 1972?", (GODFATHER,)),
    RetrievalCase("godfather_sequel_director", "Who directed The Godfather Part II?", (GODFATHER_II,)),
    RetrievalCase("coppola_pair", "Find both Godfather movies directed by Francis Ford Coppola.", (GODFATHER, GODFATHER_II), 2),
    RetrievalCase("coppola_comparison", "Who directed the original Godfather movie and its 1974 sequel?", (GODFATHER, GODFATHER_II), 2),
    RetrievalCase("badlands_chase", "What happens when Kit tries to escape the police in Badlands?", (BADLANDS_CHASE,)),
    RetrievalCase("vanishing_point_chase", "Which film follows Kowalski as police pursue him across the desert?", (VANISHING_POINT_CHASE,)),
    RetrievalCase("car_chase_pair", "Find two movies with car chases and compare them.", (BADLANDS_CHASE, VANISHING_POINT_CHASE), 2),
    RetrievalCase("police_pursuit_pair", "Find two films where the police pursue a driver on the road.", (BADLANDS_CHASE, VANISHING_POINT_CHASE), 2),
)
