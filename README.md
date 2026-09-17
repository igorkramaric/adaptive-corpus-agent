# Movie dataset ingestion

Install the dependencies from `requirements.txt`. PostgreSQL must be running
with the pgvector extension installed on the server. Django migrations enable
the extension in the database.

The default database is `agentlab`, using the local PostgreSQL socket and the
current operating-system user. Set `PGDATABASE`, `PGUSER`, `PGPASSWORD`,
`PGHOST`, and `PGPORT` to use another local or remote PostgreSQL instance.

```bash
createdb agentlab
python src/manage.py migrate
python src/manage.py ingest_movies
```

`ingest_movies` reads every JSON file in `src/movies/dataset/wikitext_clean`.
The first run downloads `sentence-transformers/all-MiniLM-L6-v2`; subsequent
runs use the cached model. Embeddings are generated locally.

Movie titles come from the JSON. Years and ranks come from JSON metadata when
present, otherwise from the `NNN_YYYY_Title.json` filename. Wikipedia titles
and URLs come from JSON metadata or the existing
`wikitext_download_report.csv`; unavailable values remain blank.

Chunking and embedding constants are in `src/movies/ingestion.py`:

- Chunk size: up to 180 MiniLM tokens, reduced when metadata needs more space.
- Overlap: 30 tokens, within the same source paragraph only.
- Embedding batch size: 32.
- Embedding dimension: 384.

The embedding input contains the movie title, year, section, optional subsection,
and chunk body. `ParagraphChunk.text` stores only the body. Chunk order starts
at zero for each movie. Empty paragraphs are skipped.

Rerunning ingestion updates the movie and replaces its chunks in a transaction.
Embedding failures leave the movie's previous chunks intact. Movies are unique
by title and year. No approximate vector index is added.

## Search playground

```bash
python src/manage.py runserver
```

Open `http://127.0.0.1:8000/` to search passages without reloading the page.
The optional max cosine distance defaults to `0.5`; lower distances indicate
closer matches. Results are strictly below that threshold and sorted by
distance. The page shows the total number of matches and the closest 100 chunks.

The async JSON endpoint is `/api/search/?q=main+actors+in+Jaws&max_distance=0.5`.
It returns `total_count`, the returned `count`, and `results`. Query embeddings
use the ingestion model, loaded once per server process. Inference runs in a
worker thread. The first search may take longer while the model loads.

Run the tests against PostgreSQL (the connection user must be able to create a
test database):

```bash
python src/manage.py test movies.tests
```

Tests use a fake encoder, so they do not download model weights.
