
import pydantic


class RAGChunkAndSrc(pydantic.BaseModel):
    chunk: list[str]
    embeddings: list[list[float]]
    source_id: str


class RAGUpsertResult(pydantic.BaseModel):
    ingested: int


class RAGSearchResult(pydantic.BaseModel):
    context: list[str]
    sources: list[str]


class RAQQueryResult(pydantic.BaseModel):
    answer: str
    sources: list[str]
    num_contexts: int
