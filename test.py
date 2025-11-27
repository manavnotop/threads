from memory.client import create_qdrant_client, ensure_collection
from memory.store import EventStore
from resolver.llm_merge import ContextMerger
from resolver.reranker import BM25Reranker


def run():
    print("Initializing test system...")

    qdrant = create_qdrant_client()
    ensure_collection(qdrant)
    store = EventStore(qdrant)
    reranker = BM25Reranker()
    merger = ContextMerger(model="openai/gpt-oss-safeguard-20b")

    print("\nInserting events...")
    store.add_event("t1", "alice", "We decided to use PostgreSQL for production", 0.7)
    store.add_event("t1", "bob", "I will create the production DB schema", 0.5)

    store.add_event("t2", "carol", "SQLite is fine for the PoC version", 0.6)
    store.add_event("t2", "dave", "I already built a prototype with SQLite", 0.5)

    query = "Are we still using Postgres?"
    recent = ["bob: Are we still using Postgres?"]

    print("\nRetrieving related...")
    related = store.search_event("t1", query, k=10)
    print(f"Found related: {len(related)}")

    print("\nBM25 reranking...")
    ranked = reranker.rerank(query, related)
    for e in ranked:
        print(f" - {e.text} ({e.thread_id})")

    print("\nMerging context...")
    merged = merger.merge(recent, ranked)
    print("\nMerged Context:\n", merged)

    print("\nFinal LLM Response:")
    final = merger.respond(merged, query)
    print(final)


if __name__ == "__main__":
    run()
