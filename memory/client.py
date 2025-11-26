from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams


def create_qdrant_client() -> QdrantClient:
    url = "http://localhost:6333"
    client = QdrantClient(url=url)
    return client


def ensure_collection(client: QdrantClient, name="events", vector_size=1536):
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
