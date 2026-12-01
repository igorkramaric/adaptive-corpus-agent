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

Run `python src/manage.py ask_movie` to enter your question at the terminal
prompt, or `python src/manage.py ask_movie --help` for more examples. Reply to
clarifying questions at the prompt and type `exit` or `quit` to leave.

LangGraph runs the agent. The model formulates search queries and calls the
local MCP server, which the command starts automatically. The agent can try
up to three searches per phase and seven per run. A clarification starts a
new search phase. PostgreSQL and the configured retrieval backend must be
available.

To send traces to LangSmith, also set these environment variables before
running the command:

```bash
export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY=your-langsmith-api-key
export LANGSMITH_PROJECT=movie-agent  # optional; this is the default
```

For an EU-region LangSmith account, also run:

```bash
export LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com
```

Tracing requires a LangSmith API key. Set `LANGSMITH_TRACING=false` to run locally without uploading traces.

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

## Retrieval evaluation

`eval_movie_retrieval` sends each question directly to the chosen search backend.
An LLM judge checks the ranked passages against reference facts, and Python
calculates Hit Rate@5, Precision@5/10, Fact Recall@5/10, MRR@10, and nDCG@10.
The **standard** suite has 20 general retrieval questions. The **entity** suite
has 20 questions about credits, relationships, exhaustive lists, and multi-hop
evidence. The command defaults to the standard suite and both backends.

Set `OPENAI_API_KEY` for the judge. Set `RETRIEVAL_JUDGE_MODEL` to override the
default `gpt-6-luna`. Start PostgreSQL for pgvector and make sure Weaviate is
running with the imported corpus before selecting that backend.

```bash
# Check the judge on six hand-labeled examples.
python src/manage.py eval_movie_retrieval --validate-judge

# Run the original retrieval questions against both backends.
python src/manage.py eval_movie_retrieval --suite standard --backend both

# Run entity questions against pgvector.
python src/manage.py eval_movie_retrieval --suite entity --backend pgvector

# Run both suites and save ranked passages, judgments, and scores.
python src/manage.py eval_movie_retrieval --suite all --backend both --output retrieval-results.json
```

With tracing enabled, open **Tracing → movie-agent-retrieval** in LangSmith
(or your configured project name with `-retrieval` appended). Find scores in
the individual trace's feedback or outputs. Filter with `tags:"suite:entity"`
or `tags:"suite:standard"`. The terminal and JSON report show backend averages
separately for each suite. Agent runs appear in the main project.

Reference: [LangChain MCP adapters](https://github.com/langchain-ai/langchain-mcp-adapters).
