from contextlib import contextmanager

import weaviate
from django.conf import settings
from weaviate.classes.config import Configure, DataType, Property


MOVIE_CHUNK_COLLECTION = "MovieChunk"


def create_movie_chunk_collection(client):
    return client.collections.create(
        name=MOVIE_CHUNK_COLLECTION,
        vector_config=Configure.Vectors.self_provided(),
        properties=[
            Property(name="movie_title", data_type=DataType.TEXT),
            Property(name="year", data_type=DataType.INT),
            Property(name="section", data_type=DataType.TEXT),
            Property(name="subsection", data_type=DataType.TEXT),
            Property(name="text", data_type=DataType.TEXT),
            Property(name="order", data_type=DataType.INT),
        ],
    )


@contextmanager
def weaviate_client():
    client = weaviate.connect_to_local(
        host=settings.WEAVIATE_HOST,
        port=settings.WEAVIATE_HTTP_PORT,
        grpc_port=settings.WEAVIATE_GRPC_PORT,
    )
    try:
        yield client
    finally:
        client.close()
