"""Optional HTTP wrapper: uvicorn src.api:app --reload   then POST /query {"query": "..."}"""
from fastapi import FastAPI
from pydantic import BaseModel

from .agent import answer
from .schema import ServiceResponse

app = FastAPI(title="Grounded clinical QA (synthetic data only)")


class Query(BaseModel):
    query: str
    prompt_version: str = "v2"


@app.post("/query", response_model=ServiceResponse)
def query(q: Query):
    return answer(q.query, prompt_version=q.prompt_version)


@app.get("/health")
def health():
    return {"ok": True}
