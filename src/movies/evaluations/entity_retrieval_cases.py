"""Credit and relationship queries labeled against the 100 cleaned articles."""

from movies.evaluations.retrieval_cases import Evidence, RetrievalCase


CHINATOWN_WRITER = Evidence("Chinatown", 1974, ("written by Robert Towne",))
NETWORK_WRITER = Evidence("Network", 1976, ("written by Paddy Chayefsky",))
TAXI_WRITER = Evidence("Taxi Driver", 1976, ("written by Paul Schrader",))
DOG_WRITER = Evidence("Dog Day Afternoon", 1975, (
    "The screenplay is written by Frank Pierson",
    "Frank Pierson was hired to write the screenplay",
))
STAR_SOLO = Evidence("Star Wars", 1977, ("Harrison Ford as Han Solo",))

GODFATHER_DIRECTOR = Evidence("The Godfather", 1972, ("directed by Francis Ford Coppola",))
PART_II_DIRECTOR = Evidence("The Godfather Part II", 1974, ("directed by Francis Ford Coppola",))
CONVERSATION_DIRECTOR = Evidence("The Conversation", 1974, ("directed by Francis Ford Coppola",))
APOCALYPSE_DIRECTOR = Evidence("Apocalypse Now", 1979, ("directed by Francis Ford Coppola",))
MEAN_STREETS_DIRECTOR = Evidence("Mean Streets", 1973, ("directed by Martin Scorsese",))
TAXI_DIRECTOR = Evidence("Taxi Driver", 1976, ("directed by Martin Scorsese",))
LAST_WALTZ_DIRECTOR = Evidence("The Last Waltz", 1978, (
    "He recruited Martin Scorsese to direct",
    "interviews conducted by director Martin Scorsese",
))
DOG_DIRECTOR = Evidence("Dog Day Afternoon", 1975, ("directed by Sidney Lumet",))
NETWORK_DIRECTOR = Evidence("Network", 1976, ("directed by Sidney Lumet",))

GODFATHER_CAZALE = Evidence("The Godfather", 1972, ("John Cazale was given the part of Fredo Corleone",))
PART_II_CAZALE = Evidence("The Godfather Part II", 1974, ("Morgana King, John Cazale, Marianna Hill",))
CONVERSATION_CAZALE = Evidence("The Conversation", 1974, ("Supporting cast members include John Cazale",))
DOG_CAZALE = Evidence("Dog Day Afternoon", 1975, ("John Cazale as Sal Naturile",))
DEER_CAZALE = Evidence("The Deer Hunter", 1978, ("John Cazale as Stanley",))
CONVERSATION_FORD = Evidence("The Conversation", 1974, ("Harrison Ford and Teri Garr appear in credited roles",))
APOCALYPSE_FORD = Evidence("Apocalypse Now", 1979, ("Harrison Ford as Colonel G. Lucas",))
GRAFFITI_FORD = Evidence("American Graffitti", 1973, ("Harrison Ford and Bo Hopkins also appear",))

BLAZING_BROOKS = Evidence("Blazing Saddles", 1974, ("directed by Mel Brooks",))
FRANKENSTEIN_BROOKS = Evidence("Young Frankenstein", 1974, ("directed by Mel Brooks",))
CHINATOWN_NICHOLSON = Evidence("Chinatown", 1974, ('Jack Nicholson as J. J. "Jake" Gittes',))
PASSENGER_NICHOLSON = Evidence("The Passenger", 1975, ("Jack Nicholson as David Locke",))
MEAN_STREETS_DE_NIRO = Evidence("Mean Streets", 1973, ("It stars Harvey Keitel and Robert De Niro",))
TAXI_DE_NIRO = Evidence("Taxi Driver", 1976, ("it stars Robert De Niro as taxi driver Travis Bickle",))
GODFATHER_PUZO = Evidence("The Godfather", 1972, ("co-wrote the screenplay with Mario Puzo",))
PART_II_PUZO = Evidence("The Godfather Part II", 1974, ("Mario Puzo, who co-wrote the screenplay with Coppola",))

CONVERSATION_HACKMAN = Evidence("The Conversation", 1974, ("Gene Hackman as surveillance expert Harry Caul",))
NIGHT_MOVES_HACKMAN = Evidence("Night Moves", 1975, ("It stars Gene Hackman as an ex-professional football player",))
DOG_PACINO = Evidence("Dog Day Afternoon", 1975, ("Al Pacino as Sonny Wortzik",))
GODFATHER_PACINO = Evidence("The Godfather", 1972, ("Michael (Al Pacino)",))
APOCALYPSE_BRANDO = Evidence("Apocalypse Now", 1979, ("Marlon Brando as Colonel Walter Kurtz",))
GODFATHER_BRANDO = Evidence("The Godfather", 1972, ("Vito (Marlon Brando)",))
FRANKENSTEIN_BOYLE = Evidence("Young Frankenstein", 1974, ("Peter Boyle portrayed the monster",))
EDDIE_COYLE_BOYLE = Evidence("The Friends of Eddie Coyle", 1973, ("It stars Robert Mitchum, Peter Boyle, and Richard Jordan",))


ENTITY_RETRIEVAL_CASES = (
    # Simple relationships.
    RetrievalCase("entity_chinatown_writer", "Who wrote the screenplay for Chinatown?", (CHINATOWN_WRITER,)),
    RetrievalCase("entity_network_writer", "Who wrote the screenplay for Network?", (NETWORK_WRITER,)),
    RetrievalCase("entity_taxi_driver_writer", "Who wrote the screenplay for Taxi Driver?", (TAXI_WRITER,)),
    RetrievalCase("entity_dog_day_writer", "Who wrote the screenplay for Dog Day Afternoon?", (DOG_WRITER,)),
    RetrievalCase("entity_han_solo_actor", "Who played Han Solo in the original Star Wars?", (STAR_SOLO,)),

    # Exhaustive within the films documented in the corpus.
    RetrievalCase("entity_coppola_directed", "List every film in the corpus directed by Francis Ford Coppola.",
                  (GODFATHER_DIRECTOR, PART_II_DIRECTOR, CONVERSATION_DIRECTOR, APOCALYPSE_DIRECTOR), 4),
    RetrievalCase("entity_scorsese_directed", "List every film in the corpus directed by Martin Scorsese.",
                  (MEAN_STREETS_DIRECTOR, TAXI_DIRECTOR, LAST_WALTZ_DIRECTOR), 3),
    RetrievalCase("entity_lumet_directed", "List every film in the corpus directed by Sidney Lumet.",
                  (DOG_DIRECTOR, NETWORK_DIRECTOR), 2),
    RetrievalCase("entity_cazale_cast", "List every film in the corpus in which John Cazale appeared.",
                  (GODFATHER_CAZALE, PART_II_CAZALE, CONVERSATION_CAZALE, DOG_CAZALE, DEER_CAZALE), 5),
    RetrievalCase("entity_ford_cast", "List every film in the corpus in which Harrison Ford appeared.",
                  (CONVERSATION_FORD, APOCALYPSE_FORD, GRAFFITI_FORD, STAR_SOLO), 4),

    # Relationships across named films.
    RetrievalCase("entity_brooks_shared_director", "Who directed both Blazing Saddles and Young Frankenstein?",
                  (BLAZING_BROOKS, FRANKENSTEIN_BROOKS), 2),
    RetrievalCase("entity_puzo_shared_writer", "Did Mario Puzo co-write both The Godfather and The Godfather Part II?",
                  (GODFATHER_PUZO, PART_II_PUZO), 2),
    RetrievalCase("entity_nicholson_roles", "Which characters did Jack Nicholson play in Chinatown and The Passenger?",
                  (CHINATOWN_NICHOLSON, PASSENGER_NICHOLSON), 2),
    RetrievalCase("entity_de_niro_scorsese_pair", "Did Robert De Niro appear in both Mean Streets and Taxi Driver?",
                  (MEAN_STREETS_DE_NIRO, TAXI_DE_NIRO), 2),
    RetrievalCase("entity_cazale_roles", "Which characters did John Cazale play in Dog Day Afternoon and The Deer Hunter?",
                  (DOG_CAZALE, DEER_CAZALE), 2),

    # Multi-hop. Both the actor-identifying passage and the destination credit count.
    RetrievalCase("entity_harry_caul_to_night_moves",
                  "Did the actor who played Harry Caul in The Conversation also appear in Night Moves?",
                  (CONVERSATION_HACKMAN, NIGHT_MOVES_HACKMAN), 2),
    RetrievalCase("entity_sonny_wortzik_to_godfather",
                  "What role in The Godfather was played by the actor who played Sonny Wortzik in Dog Day Afternoon?",
                  (DOG_PACINO, GODFATHER_PACINO), 2),
    RetrievalCase("entity_kurtz_to_godfather",
                  "What role in The Godfather was played by the actor who played Colonel Kurtz in Apocalypse Now?",
                  (APOCALYPSE_BRANDO, GODFATHER_BRANDO), 2),
    RetrievalCase("entity_han_solo_to_apocalypse",
                  "What role in Apocalypse Now was played by the actor who played Han Solo in Star Wars?",
                  (STAR_SOLO, APOCALYPSE_FORD), 2),
    RetrievalCase("entity_monster_to_eddie_coyle",
                  "Did the actor who played the monster in Young Frankenstein also appear in The Friends of Eddie Coyle?",
                  (FRANKENSTEIN_BOYLE, EDDIE_COYLE_BOYLE), 2),
)
