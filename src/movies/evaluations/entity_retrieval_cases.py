"""Credit and relationship queries labeled against the 100 cleaned articles."""

from movies.evaluations.retrieval_cases import RetrievalCase


CHINATOWN_WRITER = "Robert Towne wrote the screenplay for Chinatown (1974)."
NETWORK_WRITER = "Paddy Chayefsky wrote the screenplay for Network (1976)."
TAXI_WRITER = "Paul Schrader wrote the screenplay for Taxi Driver (1976)."
DOG_WRITER = "Frank Pierson wrote the screenplay for Dog Day Afternoon (1975)."
STAR_SOLO = "Harrison Ford played Han Solo in Star Wars (1977)."

GODFATHER_DIRECTOR = "Francis Ford Coppola directed The Godfather (1972)."
PART_II_DIRECTOR = "Francis Ford Coppola directed The Godfather Part II (1974)."
CONVERSATION_DIRECTOR = "Francis Ford Coppola directed The Conversation (1974)."
APOCALYPSE_DIRECTOR = "Francis Ford Coppola directed Apocalypse Now (1979)."
MEAN_STREETS_DIRECTOR = "Martin Scorsese directed Mean Streets (1973)."
TAXI_DIRECTOR = "Martin Scorsese directed Taxi Driver (1976)."
LAST_WALTZ_DIRECTOR = "Martin Scorsese directed The Last Waltz (1978)."
DOG_DIRECTOR = "Sidney Lumet directed Dog Day Afternoon (1975)."
NETWORK_DIRECTOR = "Sidney Lumet directed Network (1976)."

GODFATHER_CAZALE = "John Cazale appeared in The Godfather (1972)."
PART_II_CAZALE = "John Cazale appeared in The Godfather Part II (1974)."
CONVERSATION_CAZALE = "John Cazale appeared in The Conversation (1974)."
DOG_CAZALE = "John Cazale played Sal Naturile in Dog Day Afternoon (1975)."
DEER_CAZALE = "John Cazale played Stanley (Stan or Stosh) in The Deer Hunter (1978)."
CONVERSATION_FORD = "Harrison Ford appeared in The Conversation (1974)."
APOCALYPSE_FORD = "Harrison Ford played Colonel G. Lucas in Apocalypse Now (1979)."
GRAFFITI_FORD = "Harrison Ford appeared in American Graffiti (1973)."

BLAZING_BROOKS = "Mel Brooks directed Blazing Saddles (1974)."
FRANKENSTEIN_BROOKS = "Mel Brooks directed Young Frankenstein (1974)."
CHINATOWN_NICHOLSON = "Jack Nicholson played Jake Gittes in Chinatown (1974)."
PASSENGER_NICHOLSON = "Jack Nicholson played David Locke in The Passenger (1975)."
MEAN_STREETS_DE_NIRO = "Robert De Niro appeared in Mean Streets (1973)."
TAXI_DE_NIRO = "Robert De Niro appeared in Taxi Driver (1976)."
GODFATHER_PUZO = "Mario Puzo co-wrote the screenplay for The Godfather (1972)."
PART_II_PUZO = "Mario Puzo co-wrote the screenplay for The Godfather Part II (1974)."

CONVERSATION_HACKMAN = "Gene Hackman played Harry Caul in The Conversation (1974)."
NIGHT_MOVES_HACKMAN = "Gene Hackman appeared in Night Moves (1975)."
DOG_PACINO = "Al Pacino played Sonny Wortzik in Dog Day Afternoon (1975)."
GODFATHER_PACINO = "Al Pacino played Michael Corleone in The Godfather (1972)."
APOCALYPSE_BRANDO = "Marlon Brando played Colonel Walter Kurtz in Apocalypse Now (1979)."
GODFATHER_BRANDO = "Marlon Brando played Vito Corleone in The Godfather (1972)."
FRANKENSTEIN_BOYLE = "Peter Boyle played the monster in Young Frankenstein (1974)."
EDDIE_COYLE_BOYLE = "Peter Boyle appeared in The Friends of Eddie Coyle (1973)."


ENTITY_RETRIEVAL_CASES = (
    # Simple relationships.
    RetrievalCase("entity_chinatown_writer", "Who wrote the screenplay for Chinatown?", (CHINATOWN_WRITER,)),
    RetrievalCase("entity_network_writer", "Who wrote the screenplay for Network?", (NETWORK_WRITER,)),
    RetrievalCase("entity_taxi_driver_writer", "Who wrote the screenplay for Taxi Driver?", (TAXI_WRITER,)),
    RetrievalCase("entity_dog_day_writer", "Who wrote the screenplay for Dog Day Afternoon?", (DOG_WRITER,)),
    RetrievalCase("entity_han_solo_actor", "Who played Han Solo in the original Star Wars?", (STAR_SOLO,)),

    # Exhaustive within the films documented in the corpus.
    RetrievalCase("entity_coppola_directed", "List every film in the corpus directed by Francis Ford Coppola.",
                  (GODFATHER_DIRECTOR, PART_II_DIRECTOR, CONVERSATION_DIRECTOR, APOCALYPSE_DIRECTOR)),
    RetrievalCase("entity_scorsese_directed", "List every film in the corpus directed by Martin Scorsese.",
                  (MEAN_STREETS_DIRECTOR, TAXI_DIRECTOR, LAST_WALTZ_DIRECTOR)),
    RetrievalCase("entity_lumet_directed", "List every film in the corpus directed by Sidney Lumet.",
                  (DOG_DIRECTOR, NETWORK_DIRECTOR)),
    RetrievalCase("entity_cazale_cast", "List every film in the corpus in which John Cazale appeared.",
                  (GODFATHER_CAZALE, PART_II_CAZALE, CONVERSATION_CAZALE,
                   "John Cazale appeared in Dog Day Afternoon (1975).",
                   "John Cazale appeared in The Deer Hunter (1978).")),
    RetrievalCase("entity_ford_cast", "List every film in the corpus in which Harrison Ford appeared.",
                  (CONVERSATION_FORD, "Harrison Ford appeared in Apocalypse Now (1979).",
                   GRAFFITI_FORD, "Harrison Ford appeared in Star Wars (1977).")),

    # Relationships across named films.
    RetrievalCase("entity_brooks_shared_director", "Who directed both Blazing Saddles and Young Frankenstein?",
                  (BLAZING_BROOKS, FRANKENSTEIN_BROOKS)),
    RetrievalCase("entity_puzo_shared_writer", "Did Mario Puzo co-write both The Godfather and The Godfather Part II?",
                  (GODFATHER_PUZO, PART_II_PUZO)),
    RetrievalCase("entity_nicholson_roles", "Which characters did Jack Nicholson play in Chinatown and The Passenger?",
                  (CHINATOWN_NICHOLSON, PASSENGER_NICHOLSON)),
    RetrievalCase("entity_de_niro_scorsese_pair", "Did Robert De Niro appear in both Mean Streets and Taxi Driver?",
                  (MEAN_STREETS_DE_NIRO, TAXI_DE_NIRO)),
    RetrievalCase("entity_cazale_roles", "Which characters did John Cazale play in Dog Day Afternoon and The Deer Hunter?",
                  (DOG_CAZALE, DEER_CAZALE)),

    # Multi-hop. Both the actor-identifying passage and the destination credit count.
    RetrievalCase("entity_harry_caul_to_night_moves",
                  "Did the actor who played Harry Caul in The Conversation also appear in Night Moves?",
                  (CONVERSATION_HACKMAN, NIGHT_MOVES_HACKMAN)),
    RetrievalCase("entity_sonny_wortzik_to_godfather",
                  "What role in The Godfather was played by the actor who played Sonny Wortzik in Dog Day Afternoon?",
                  (DOG_PACINO, GODFATHER_PACINO)),
    RetrievalCase("entity_kurtz_to_godfather",
                  "What role in The Godfather was played by the actor who played Colonel Kurtz in Apocalypse Now?",
                  (APOCALYPSE_BRANDO, GODFATHER_BRANDO)),
    RetrievalCase("entity_han_solo_to_apocalypse",
                  "What role in Apocalypse Now was played by the actor who played Han Solo in Star Wars?",
                  (STAR_SOLO, APOCALYPSE_FORD)),
    RetrievalCase("entity_monster_to_eddie_coyle",
                  "Did the actor who played the monster in Young Frankenstein also appear in The Friends of Eddie Coyle?",
                  (FRANKENSTEIN_BOYLE, EDDIE_COYLE_BOYLE)),
)
