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

## MCP server

Run the `movies` FastMCP server over stdio with the same Python environment and
database settings as Django:

```bash
python src/manage.py run_mcp
```

This command waits for an MCP client on stdin; it does not start an HTTP server.
Configure a local MCP client to launch it, using absolute paths, for example:

```json
{
  "mcpServers": {
    "movies": {
      "command": "/absolute/path/to/venv/bin/python",
      "args": ["/absolute/path/to/agentlab/src/manage.py", "run_mcp"]
    }
  }
}
```

Set the client's server environment variables for PostgreSQL if needed. The
official `mcp` SDK is pinned to its 1.x release line, which provides FastMCP.

The server exposes these equivalent comparison tools:

```python
search_movies_pgvector(query: str, movie_title: str | None = None,
                       max_distance: float = 0.5, limit: int = 10)
search_movies_weaviate(query: str, movie_title: str | None = None,
                       max_distance: float = 0.5, limit: int = 10)
```

Both return `movie`, `year`, `section`, `subsection`, `distance`, and `text`.
Use the same arguments for both in MCP Inspector to compare their passages and
distances. `search_movies` remains as a pgvector-backed compatibility tool for
the existing agent, which only loads that tool and whose behavior is unchanged.

Use a natural-language query such as `main actors in Jaws`. The optional movie
title is an exact, case-insensitive filter. Distance must be between 0 and 2;
the pgvector backend returns results strictly below that threshold. Weaviate
uses hybrid search with equal BM25 and vector weights (`alpha=0.5`); its
threshold applies to the vector portion of the search. Both use the same
normalized MiniLM query vectors, but Weaviate's HNSW index is approximate, so
ordering and boundary results can differ slightly. pgvector returns cosine
distance (lower is closer); Weaviate returns a hybrid relevance score in the
same `distance` field (higher is more relevant). The limit must be a positive
integer.

When `movie_title` is supplied, it is also included in the query embedding
to match the movie context stored in the passage embeddings.

The SDK exposes the list under `result` in MCP structured content, along with
its JSON text representation. An empty list means no passages matched. Both
backends share the cached MiniLM query encoder with the web playground; the
first call loads the model. Weaviate must first contain `MovieChunk` objects;
run `ingest_weaviate` if the collection has been deleted or has not been
imported yet.

## Experimental movie agent

Install the updated requirements and set `OPENAI_API_KEY` in your environment,
then ask one question:

```bash
python -m pip install -r requirements.txt
python src/manage.py ask_movie "What problems did they have while filming Jaws?"
```

To send traces to LangSmith, also set these environment variables before
running the command:

```bash
export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY=your-langsmith-api-key
export LANGSMITH_PROJECT=movie-agent  # optional; this is the default
```

For an EU-region LangSmith account, also set
`LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com`.

Tracing is optional. Without both `LANGSMITH_TRACING=true` and
`LANGSMITH_API_KEY`, the agent runs normally without sending traces.

## Local Weaviate

The local Weaviate service uses `localhost:8080` for HTTP and `localhost:50051`
for gRPC. Override either with `WEAVIATE_HOST`, `WEAVIATE_HTTP_PORT`, or
`WEAVIATE_GRPC_PORT`, then verify the connection with:

```bash
python src/manage.py check_weaviate
```

## Weaviate movie-chunk ingestion

`ingest_weaviate` copies the existing `ParagraphChunk` text, metadata, and
stored 384-dimensional MiniLM embeddings from PostgreSQL into Weaviate's
`MovieChunk` collection. It does not load the embedding model or generate new
vectors. The collection is configured to accept externally supplied vectors.

```bash
# Import all existing chunks.
python src/manage.py ingest_weaviate

# Try one movie or a small number of chunks first.
python src/manage.py ingest_weaviate --movie "Jaws"
python src/manage.py ingest_weaviate --limit 10

# Delete and recreate the collection, then re-import the corpus.
python src/manage.py ingest_weaviate --rebuild
```

Objects use stable IDs based on their PostgreSQL chunk IDs, so re-running the
command refreshes the imported objects without creating duplicates. To inspect
the final object count manually, run:

```bash
python src/manage.py shell -c '
from movies.weaviate import MOVIE_CHUNK_COLLECTION, weaviate_client
with weaviate_client() as client:
    print(client.collections.use(MOVIE_CHUNK_COLLECTION).aggregate.over_all().total_count)
'
```

Omit the question to start a terminal chat. When the corpus needs more context,
the agent asks one follow-up question and retains the full conversation history.
Type `exit` or `quit` to leave. The command uses `gpt-4.1-mini` through
LangChain, launches `run_mcp` with the same Python interpreter and environment,
and discovers its tools through `langchain-mcp-adapters`. The model chooses tool
calls, receives the retrieved passages, and produces the final answer printed by
the command. Each search call is printed while the agent runs. One MCP session
stays open for the whole terminal conversation and closes when it ends.
PostgreSQL and the ingested corpus must already be available; you do not need to
start the MCP server separately.

The question and retrieved passages are sent to OpenAI. This is a terminal-only
demo with no persistent conversation memory.
The agent is instructed to retry empty or irrelevant searches (up to three
searches total). LangChain also enforces that per-turn `search_movies` limit;
an attempted fourth call is returned to the model as a tool-limit message.
Routine MCP and HTTP
info logs and model-loading progress bars are suppressed; warnings remain visible.

## Learning from reviewed follow-up decisions

Run `python src/manage.py ask_movie "Your question"`. When the agent escalates
a tentative decision for review, `yes` agrees, `no` reverses it, and `skip`
continues without learning. For `yes` or `no`, the model proposes exactly one
short rule and its applicable situation. Enter `approve` or `reject` at the
next pause. Only approval saves the rule, situation, and resolved
`FOLLOW_UP`/`NO_FOLLOW_UP` decision to the existing PostgreSQL procedural store.
The current task then continues with the reviewed decision.

Inspect saved rules with `python src/manage.py memory list` and reset them with
`python src/manage.py memory clear`. Evaluation runs stop at the first review
or clarification without requesting input, generating rules, or saving memory.
Generation and storage failures are logged and the reviewed decision still
continues. Approval pauses only survive within the current CLI process.

## Movie agent evaluation

The editable evaluation cases live in `src/movies/evaluations/cases.py`. They
exercise one independent agent turn each and make real OpenAI and MCP calls, so
they are separate from the unit-test suite. Run them with:

```bash
python src/manage.py eval_movie_agent
python src/manage.py eval_movie_agent --output movie-agent-eval-results.json
```

The command prints one status line per case and a summary of completed runs,
errors, and expected-behavior matches. The optional JSON output contains each
question, category, expected behavior, response, follow-up flag, elapsed time,
and any error. Edit or add dictionaries in `EVAL_CASES` to change the suite.

References: [LangChain MCP adapters](https://github.com/langchain-ai/langchain-mcp-adapters)
and [OpenAI model documentation](https://developers.openai.com/api/docs/models/gpt-4.1-mini).
