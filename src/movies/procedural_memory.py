"""Persistent procedural memory, isolated from the movie corpus."""

from contextlib import contextmanager
from functools import lru_cache
from uuid import uuid4

from django.db import connection
from langgraph.store.postgres import PostgresStore
from langmem import create_memory_store_manager
from psycopg.conninfo import make_conninfo
from transformers.utils.logging import disable_progress_bar

from movies.dataset_pipeline.ingestion import load_encoder


NAMESPACE = ("movie_agent", "procedural_memory")


@lru_cache(maxsize=1)
def _memory_encoder():
    disable_progress_bar()
    return load_encoder()


def _embed_memory(texts):
    return _memory_encoder().encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).tolist()


INDEX = {
    "dims": 384,
    "embed": _embed_memory,
    "fields": ["situation", "procedure"],
}


def _connection_string():
    settings = connection.settings_dict
    return make_conninfo(
        dbname=settings["NAME"], user=settings["USER"] or None,
        password=settings["PASSWORD"] or None, host=settings["HOST"] or None,
        port=settings["PORT"] or None,
    )


@contextmanager
def procedural_store():
    with PostgresStore.from_conn_string(_connection_string(), index=INDEX) as store:
        store.setup()
        yield store


def store_procedure(situation, procedure, metadata=None):
    with procedural_store() as store:
        for item in store.search(NAMESPACE, limit=100):
            if item.value["situation"] == situation and item.value["procedure"] == procedure:
                return item.key
        key = str(uuid4())
        store.put(NAMESPACE, key, {
            "situation": situation, "procedure": procedure, "metadata": metadata or {},
        })
        return key


def retrieve_procedures(situation, limit=3):
    with procedural_store() as store:
        return store.search(NAMESPACE, query=situation, limit=limit)


def list_procedures():
    with procedural_store() as store:
        return store.search(NAMESPACE, limit=100)


def clear_procedures():
    with procedural_store() as store:
        items = store.search(NAMESPACE, limit=1000)
        for item in items:
            store.delete(NAMESPACE, item.key)
        return len(items)


def procedural_memory_manager(store):
    """LangMem manager reserved for approved-rule consolidation in Stage 2."""
    return create_memory_store_manager(
        "openai:gpt-5.4-mini", namespace=NAMESPACE, store=store,
        instructions="Maintain concise, general procedural guidance for a movie agent.",
    )
