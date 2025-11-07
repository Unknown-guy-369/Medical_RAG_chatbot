from fastapi import FastAPI
from pydantic import BaseModel
from typing import List


class QueryRequest(BaseModel):
    query:str
    top_k:int | None = 5

class QueryResponse(BaseModel):
    answer:str
    context:List[str]

# FastAPI instance

app = FastAPI()

# POST request routed

@app.post("/query",response_model=QueryResponse)
def QueryRoute(req:QueryRequest):
    answer="This is the model answer"
    context=["Rref1","Ref2"]
    return QueryResponse(answer=answer,context=context)