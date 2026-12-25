import logging
from fastapi import FastAPI
import inngest
import inngest.fast_api
from dotenv import load_dotenv
import uuid
import os
import datetime
import httpx
from inngest.experimental import ai
from data_loader import load_and_chunk_pdf
from vector_db import QdrantStorage
from custom_types import RAGChunkAndSrc, RAGUpsertResult, RAGSearchResult, RAQQueryResult
#dotenv is used to load environment variables from a .env file. This allows us to keep sensitive information, such as API keys and database credentials, out of our codebase and easily configurable.
load_dotenv()
#here we are creating an instance of the Inngest client. We are passing in the app_id, logger, is_production, and serializer parameters. The app_id is used to identify our application, the logger is used to log messages, the is_production parameter is used to indicate whether we are in production or development mode, and the serializer is used to serialize and deserialize data.
inngest_client = inngest.Inngest(
    app_id = "rag_app",
    logger = logging.getLogger("uvicorn"),
    is_production = False,
    serializer = inngest.PydanticSerializer()

)
#inngest is used to create a function that will be triggered when a PDF is ingested. The function will return a message indicating that the PDF ingestion has started.
#it is used for background processing of the PDF ingestion task. The function will be triggered by an event called "rag.ingest_pdf". The function will return a message indicating that the PDF ingestion has started.
@inngest_client.create_function(
    fn_id="RAG: Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag.ingest_pdf" ), 
    throttle=inngest.Throttle(
    limit=2,
    period=datetime.timedelta(minutes=1)
),
rate_limit=inngest.RateLimit(
    limit=1,
    period=datetime.timedelta(hours=4),
    key="event.data.source_id",
),

)
# async is used for io-bound operations, such as reading a PDF file from disk or making a network request to a vector database. It allows the function to run asynchronously, which can improve performance and responsiveness.
#async function is used to handle the PDF ingestion process. It takes a context object as an argument and returns a message indicating that the PDF ingestion has started.
async def rag_ingest_pdf(ctx: inngest.Context):
    def _load(ctx: inngest.Context) -> RAGChunkAndSrc:
        pdf_path = ctx.event.data.get("pdf_path")
        # Implementation for loading and chunking PDF
        source_id = ctx.event.data.get("source_id",pdf_path)
        nodes = load_and_chunk_pdf(pdf_path)

        chunks = [node.get_content() for node in nodes]
        embeddings = [node.embedding for node in nodes]

        return RAGChunkAndSrc(
         chunk=chunks,
         embeddings=embeddings,
         source_id=source_id
)
    def _upsert(chunks_and_src: RAGChunkAndSrc) -> RAGUpsertResult:
        chunks = chunks_and_src.chunk
        vecs = chunks_and_src.embeddings
        source_id = chunks_and_src.source_id

        ids = [
            str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}_{i}"))
            for i in range(len(chunks))
        ]

        payloads = [
            {"source": source_id, "text": chunks[i]}
            for i in range(len(chunks))
        ]

        QdrantStorage().upsert(ids, vecs, payloads)

        return RAGUpsertResult(ingested=len(chunks))
    chunks_and_src = await ctx.step.run("load-and-chunk", lambda: _load(ctx), output_type=RAGChunkAndSrc)
    ingested = await ctx.step.run("embed-and-upsert", lambda: _upsert(chunks_and_src), output_type=RAGUpsertResult)
    return ingested.model_dump()# it is used to convert the ingested object into a dictionary format that can be easily serialized and returned as a response. The model_dump() method is provided by Pydantic and allows us to convert the Pydantic model instance into a dictionary representation, which can then be returned as a JSON response from the API endpoint.
   # we can remove await for parrel execution of the two steps. This allows us to run the two steps concurrently, which can improve performance and reduce the overall time taken for the PDF ingestion process. 
app = FastAPI()
#here we are serving the FastAPI app using inngest.fast_api.serve. This allows us to handle incoming requests and trigger the rag_ingest_pdf function when the "rag.ingest_pdf" event is received.
# we are connceting the fastapi app with inngest client and the rag_ingest_pdf function. This allows us to handle incoming requests and trigger the rag_ingest_pdf function when the "rag.ingest_pdf" event is received.
@inngest_client.create_function(
    fn_id="RAG: Query PDF",
    trigger=inngest.TriggerEvent(event="rag.query_pdf_ai")
)
async def rag_query_pdf_ai(ctx: inngest.Context):
    def _search(question: str, top_k: int = 5) -> RAGSearchResult:
        from data_loader import embed_model

        query_vec = embed_model.get_query_embedding(question)
        store = QdrantStorage()
        found = store.search(query_vec, top_k=top_k)
        contexts = found.get("contexts", found.get("context", []))
        return RAGSearchResult(
            context=contexts,
            sources=found.get("sources", [])
        )

    question = ctx.event.data.get("question")
    top_k = int(ctx.event.data.get("top_k", 5))
    found = await ctx.step.run(
        "embed-and-search",

        lambda: _search(question, top_k),
        output_type=RAGSearchResult
    )

    context_block = "\n\n".join(f"- {context}" for context in found.context)

    user_content = (
        "Use the following context to answer the question.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n"
        "Answer concisely using the context above."
    )

    def generate_answer(content: str) -> str:
        account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID")
        api_token = os.getenv("CLOUDFLARE_API_TOKEN")

        if not account_id or not api_token:
            raise RuntimeError(
                "CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN must be set"
            )

        url = (
            f"https://api.cloudflare.com/client/v4/accounts/"
            f"{account_id}/ai/run"
        )

        payload = {
            "model": "@cf/google/gemma-4-26b-a4b-it",
            "input": {
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Answer using only the provided context. "
                            "If the answer is not in the context, say "
                            "'I don't know'."
                        )
                    },
                    {
                        "role": "user",
                        "content": content
                    }
                ]
            },
            "max_tokens": 1024,
            "temperature": 0.2
        }

        response = httpx.post(
            url,
            headers={
                "Authorization": f"Bearer {api_token}",
                "Content-Type": "application/json"
            },
            json=payload,
            timeout=120
        )

        response.raise_for_status()

        result = response.json()

        answer = result["result"]["choices"][0]["message"]["content"]

        return answer.strip()

    answer = await ctx.step.run(
        "llm-answer",
        lambda: generate_answer(user_content)
    )
    return {
        "answer": answer,
        "sources": found.sources,
        "num_contexts": len(found.context)
    }

inngest.fast_api.serve(app, inngest_client, functions=[rag_ingest_pdf, rag_query_pdf_ai])
