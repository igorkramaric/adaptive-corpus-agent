from contextlib import contextmanager

import weaviate
from django.conf import settings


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
