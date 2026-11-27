"""The original movie retrieval cases."""

from movies.evaluations.retrieval_cases import RetrievalCase


JAWS_SHARK = "The mechanical shark props repeatedly malfunctioned during Jaws (1975)."
JAWS_DELAYS = "The ocean shoot for Jaws (1975) ran behind schedule."
JAWS_BUDGET = "Jaws (1975) went over its production budget."
DOUNE = "Monty Python and the Holy Grail (1975) filmed at Doune Castle."
STALKER = "Monty Python and the Holy Grail (1975) filmed at Castle Stalker."
GRAIL_CASTLES = (
    DOUNE, STALKER,
    "Monty Python and the Holy Grail (1975) filmed a castle exterior at Kidwelly Castle.",
    "Monty Python and the Holy Grail (1975) filmed a castle exterior at Bodiam Castle.",
)
COFFY_CAST = "Pam Grier played the vigilante title character in Coffy (1973)."
COFFY_REVENGE = "The vigilante in Coffy (1973) seeks revenge against a heroin dealer."
HOSPITAL = "One Flew Over the Cuckoo’s Nest (1975) filmed at Oregon State Hospital."
OREGON_HOSPITAL = "Oregon State Hospital in Salem, Oregon, was an operating psychiatric hospital during filming."
ALIEN_CREATURE = "H. R. Giger designed the alien creature for Alien (1979)."
ALIEN_ENVIRONMENT = "H. R. Giger designed alien environments for Alien (1979), including the derelict spacecraft."
GODFATHER = "Francis Ford Coppola directed The Godfather (1972)."
GODFATHER_II = "Francis Ford Coppola directed The Godfather Part II (1974)."
GODFATHER_SEQUEL = "The Godfather Part II (1974) is a sequel to The Godfather (1972)."
BADLANDS_CHASE = "Kit leads the police on a car chase in Badlands (1971)."
BADLANDS_CAPTURE = "Police catch Kit after the car chase in Badlands (1971)."
VANISHING_POINT_CHASE = "Police pursue Kowalski as he drives through the desert in Vanishing Point (1971)."
SMOKEY_CHASE = "Sheriff Buford T. Justice pursues Bandit on the road in Smokey and the Bandit (1977)."
ROAD_CHASES = (
    BADLANDS_CHASE, VANISHING_POINT_CHASE, SMOKEY_CHASE,
    "Police pursue Preach as he drives a Cadillac in Cooley High (1975).",
)


STANDARD_RETRIEVAL_CASES = (
    RetrievalCase("jaws_filming", "What problems did they have while filming Jaws?", (JAWS_SHARK, JAWS_DELAYS, JAWS_BUDGET)),
    RetrievalCase("jaws_prop", "Why did Spielberg have trouble with the shark prop in Jaws?", ("Salt water entered the pneumatic hoses of the shark props in Jaws (1975).",
                   "Water resistance fractured the shark props’ frames in Jaws (1975).")),
    RetrievalCase("jaws_malfunction", "Which film had unreliable mechanical sharks on set?", (JAWS_SHARK,)),
    RetrievalCase("grail_filming", "Where was Monty Python and the Holy Grail filmed?", ("Monty Python and the Holy Grail (1975) was filmed mostly in Scotland.", DOUNE, STALKER)),
    RetrievalCase("grail_locations", "What castles were used as locations for Monty Python and the Holy Grail?", GRAIL_CASTLES),
    RetrievalCase("grail_scotland", "Which comedy was filmed at Doune Castle and Castle Stalker?", (DOUNE, STALKER)),
    RetrievalCase("coffy_star", "Who played the vigilante in Coffy?", (COFFY_CAST,)),
    RetrievalCase("coffy_lead", "Which movie stars Pam Grier as a vigilante taking revenge on a drug dealer?", (COFFY_CAST, COFFY_REVENGE)),
    RetrievalCase("cuckoos_nest_hospital", "What real hospital was used to film One Flew Over the Cuckoo's Nest?", (HOSPITAL,)),
    RetrievalCase("cuckoos_nest_location", "Which film was shot at an actual psychiatric hospital in Oregon?", (HOSPITAL, OREGON_HOSPITAL)),
    RetrievalCase("alien_design", "Who designed the alien creature and environments for Alien?", (ALIEN_CREATURE, ALIEN_ENVIRONMENT)),
    RetrievalCase("giger_design", "Which movie used creature designs by the Swiss artist H. R. Giger?", (ALIEN_CREATURE,)),
    RetrievalCase("godfather_director", "Who directed The Godfather from 1972?", (GODFATHER,)),
    RetrievalCase("godfather_sequel_director", "Who directed The Godfather Part II?", (GODFATHER_II,)),
    RetrievalCase("coppola_pair", "Find both Godfather movies directed by Francis Ford Coppola.", (GODFATHER, GODFATHER_II)),
    RetrievalCase("coppola_comparison", "Who directed the original Godfather movie and its 1974 sequel?", (GODFATHER, GODFATHER_II, GODFATHER_SEQUEL)),
    RetrievalCase("badlands_chase", "What happens when Kit tries to escape the police in Badlands?", (BADLANDS_CHASE, BADLANDS_CAPTURE)),
    RetrievalCase("vanishing_point_chase", "Which film follows Kowalski as police pursue him across the desert?", (VANISHING_POINT_CHASE,)),
    RetrievalCase("car_chase_pair", "Find two movies with car chases and compare them.", ROAD_CHASES, required_facts=2),
    RetrievalCase("police_pursuit_pair", "Find two films where the police pursue a driver on the road.", ROAD_CHASES, required_facts=2),
)
