from typing import Literal

from pydantic import BaseModel


class Event(BaseModel):
    event_id: str
    thread_id: str
    author: str
    text: str
    ts: float
    importance: float
    msg_type: Literal["user", "assistant"]
