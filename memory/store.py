import time
import uuid
from typing import Literal

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue, PointStruct
from sentence_transformers import SentenceTransformer

from memory.schema import Event


class EventStore:
    def __init__(self, client: QdrantClient, collection="events"):
        self.client = client
        self.collection = collection

        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    def add_event(
        self,
        thread_id: str,
        author: str,
        text: str,
        importance: float = 0.5,
        msg_type: Literal["user", "assistant"] = "user",
    ):
        eid = str(uuid.uuid4())
        ts = time.time()

        vector = self.model.encode(text).tolist()

        payload = {
            "event_id": eid,
            "thread_id": thread_id,
            "author": author,
            "text": text,
            "ts": ts,
            "importance": importance,
            "msg_type": msg_type,
        }

        point = PointStruct(id=eid, vector=vector, payload=payload)

        self.client.upsert(self.collection, [point])

        return Event(**payload)

    def search_event(self, thread_id: str, query: str, k: int = 10):
        vector = self.model.encode(query).tolist()

        flt = Filter(
            must_not=[
                FieldCondition(key="thread_id", match=MatchValue(value=thread_id))
            ]
        )

        hits = self.client.query_points(
            collection_name=self.collection,
            query=vector,
            limit=k,
            with_payload=True,
            query_filter=flt,
        )

        results = [
            {"score": float(h.score), "event": Event(**h.payload)} for h in hits.points
        ]

        return results

    def get_thread_events(self, thread_id):
        return self.client.scroll(
            self.collection,
            limit=1000,
            with_payload=True,
            scroll_filter=Filter(
                must=[
                    FieldCondition(key="thread_id", match=MatchValue(value=thread_id))
                ]
            ),
        )[0]
