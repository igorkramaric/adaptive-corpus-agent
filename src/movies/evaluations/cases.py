"""Editable evaluation cases for the movie agent."""

EVAL_CASES = [
    # {
    #     "id": "jaws_filming_problems",
    #     "category": "straightforward_rag",
    #     "question": "What problems did they have while filming Jaws?",
    #     "expected_behavior": "answer",
    # },
    # {
    #     "id": "holy_grail_locations",
    #     "category": "straightforward_rag",
    #     "question": "Where was Monty Python and the Holy Grail filmed?",
    #     "expected_behavior": "answer",
    # },
    # {
    #     "id": "coffy_creator_and_star",
    #     "category": "straightforward_rag",
    #     "question": "Who wrote and directed Coffy, and who played its lead?",
    #     "expected_behavior": "answer",
    # },
    # {
    #     "id": "cuckoos_nest_hospital",
    #     "category": "straightforward_rag",
    #     "question": (
    #         "Why did One Flew Over the Cuckoo's Nest film at Oregon State Hospital?"
    #     ),
    #     "expected_behavior": "answer",
    # },
    # {
    #     "id": "alien_design",
    #     "category": "straightforward_rag",
    #     "question": "Who designed the alien creature and environments for Alien?",
    #     "expected_behavior": "answer",
    # },
    # {
    #     "id": "vague_director",
    #     "category": "ambiguous_follow_up",
    #     "question": "Tell me about the director.",
    #     "expected_behavior": "follow_up",
    # },
    # {
    #     "id": "vague_filming",
    #     "category": "ambiguous_follow_up",
    #     "question": "What happened during filming?",
    #     "expected_behavior": "follow_up",
    # },
    # {
    #     "id": "vague_controversy",
    #     "category": "ambiguous_follow_up",
    #     "question": "Why was it controversial?",
    #     "expected_behavior": "follow_up",
    # },
    {
        "id": "nolan_absent_from_corpus",
        "category": "insufficient_retrieval",
        "question": "Which movie in this corpus was directed by Christopher Nolan?",
        "expected_behavior": "follow_up",
    },
    # {
    #     "id": "dune_absent_from_corpus",
    #     "category": "insufficient_retrieval",
    #     "question": "What did critics say about Dune from 1984?",
    #     "expected_behavior": "follow_up",
    # },
    # {
    #     "id": "wizard_of_oz_absent_from_corpus",
    #     "category": "insufficient_retrieval",
    #     "question": "Who played Dorothy in The Wizard of Oz?",
    #     "expected_behavior": "follow_up",
    # },
    # {
    #     "id": "holy_grail_ending",
    #     "category": "retrieval_retry",
    #     "question": "How does Monty Python and the Holy Grail end?",
    #     "expected_behavior": "answer",
    # },
    # {
    #     "id": "cuckoos_nest_casting",
    #     "category": "retrieval_retry",
    #     "question": (
    #         "Why was Jack Nicholson cast as McMurphy in One Flew Over the "
    #         "Cuckoo's Nest?"
    #     ),
    #     "expected_behavior": "answer",
    # },
    # {
    #     "id": "godfather_coppola_films",
    #     "category": "cross_movie",
    #     "question": "Name two movies in this corpus directed by Francis Ford Coppola.",
    #     "expected_behavior": "answer",
    # },
    # {
    #     "id": "seventies_directors",
    #     "category": "cross_movie",
    #     "question": "List up to three directors of movies in this corpus released in 1972.",
    #     "expected_behavior": "answer",
    # },
    # {
    #     "id": "holy_grail_and_cuckoos_nest_production",
    #     "category": "cross_movie",
    #     "question": (
    #         "Compare one production challenge for Monty Python and the Holy Grail "
    #         "with one for One Flew Over the Cuckoo's Nest."
    #     ),
    #     "expected_behavior": "answer",
    # },
    # {
    #     "id": "jaws_and_alien_production",
    #     "category": "cross_movie",
    #     "question": "What production difficulties are described for both Jaws and Alien?",
    #     "expected_behavior": "answer",
    # },
]
