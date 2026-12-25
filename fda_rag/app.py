from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .answer import ask, index
from .retrieve import embed


@asynccontextmanager
async def lifespan(_):
    index()
    embed(["warm up"])  # load the model before the first question
    yield


app = FastAPI(title="FDA Label RAG", lifespan=lifespan)


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.post("/api/ask")
def ask_label(q: Question):
    return ask(q.question)


@app.get("/api/drugs")
def drugs():
    return sorted(index().drugs)


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")
