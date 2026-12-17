"""Start with uvicorn api:app after training locally."""
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field, ConfigDict

from router import route


@asynccontextmanager
async def lifespan(app):
    path = Path("artifacts/router.joblib")
    if not path.is_file():
        raise RuntimeError("Run python router.py before starting the API.")
    # Never deserialize uploaded files. Load only the artifact built by this project.
    app.state.bundle = joblib.load(path)
    yield
    del app.state.bundle


app = FastAPI(title="Ticket-Router-Lab", version="1.0", lifespan=lifespan)


class Query(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    text: str = Field(min_length=1, max_length=1000, examples=["Where is my new card? It has not arrived yet."])


@app.get("/health")
def health():
    return {"status": "ready", "project": app.title}


@app.post("/route")
def predict(query: Query):
    return route(app.state.bundle, query.text)
