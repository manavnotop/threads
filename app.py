from fastapi import FastAPI
from pydantic import BaseModel

from memory.client import create_qdrant_client, ensure_collection
from memory.store import EventStore
from resolver.llm_merge import ContextMerger
from resolver.reranker import BM25Reranker

app = FastAPI()

qdrant = create_qdrant_client()
ensure_collection(qdrant)
store = EventStore(qdrant)

reranker = BM25Reranker()
# add model before testing this
merger = ContextMerger(model="")


class AddEvent(BaseModel):
    thread_id: str
    author: str
    text: str
    importance: int = 0.5
    msg_type: str = "user"


class ChatReq(BaseModel):
    thread_id: str
    last_message: list
    query: str


@app.post("/event")
def add_event(req: AddEvent):
    event = store.add_event(
        req.thread_id, req.author, req.text, req.importance, req.msg_type
    )
    return {"event": event.model_dump()}


@app.post("/chat")
def chat(req: ChatReq):
    related = store.search_event(req.thread_id, req.query, k=5)
    reranked = reranker.rerank(req.query, related)
    merged = merger.merge(req.last_message, reranked)

    final_answer = merger.respond(merged, req.query)
    store.add_event(req.thread_id, "assistant", final_answer, 0.7, "assistant")

    return {
        "merged_context": merged,
        "response": final_answer,
        "related_events": [e.dict() for e in reranked],
    }


@app.get("/threads/{thread_id}")
def get_events(thread_id: str):
    items = store.get_thread_events(thread_id)
    return {"events": items}
