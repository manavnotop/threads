import os

import requests
from dotenv import load_dotenv

load_dotenv()
OPENROUTER_KEY = os.environ.get("OPENROUTER_API_KEY")


class ContextMerger:
    def __init__(self, model="openai/gpt-4o-mini"):
        self.model = model

    def _call_llm(self, system, user):
        url = "https://openrouter.ai/api/v1/chat/completions"

        headers = {
            "Authorization": f"Bearer {OPENROUTER_KEY}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }

        resp = requests.post(url, json=payload, headers=headers)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    def merge(self, thread_messages, related_events):
        related_text = "\n".join(
            f"[{e.thread_id} | {e.author}] {e.text}" for e in related_events
        )

        system = (
            "You merge conversation context from different threads. "
            "Keep it concise, factual, and highlight contradictions."
        )

        user = (
            f"Thread messages:\n{thread_messages}\n\n"
            f"Related events:\n{related_text}\n\n"
            "Produce a merged summary (4–6 sentences)."
        )

        return self._call_llm(system, user)

    def respond(self, merged_context, query):
        system = f"Use this context:\n{merged_context}"
        user = query
        return self._call_llm(system, user)
