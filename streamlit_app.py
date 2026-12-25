
import asyncio
from pathlib import Path
import time
import os

import streamlit as st
import inngest
import requests
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="RAG AI Assistant",
    page_icon="📄",
    layout="centered"
)


# ---------------- INNGEST CLIENT ----------------

@st.cache_resource
def get_inngest_client():
    return inngest.Inngest(
        app_id="rag_app",
        is_production=False
    )


# ---------------- PDF UPLOAD ----------------

def save_uploaded_pdf(file) -> Path:
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(parents=True, exist_ok=True)

    file_path = uploads_dir / Path(file.name).name
    file_path.write_bytes(file.getbuffer())

    return file_path


async def send_rag_ingest_event(pdf_path: Path):
    client = get_inngest_client()

    result = await client.send(
        inngest.Event(
            name="rag.ingest_pdf",
            data={
                "pdf_path": str(pdf_path.resolve()),
                "source_id": pdf_path.name
            }
        )
    )

    return result[0]


# ---------------- QUERY EVENT ----------------

async def send_rag_query_event(question: str, top_k: int):
    client = get_inngest_client()

    result = await client.send(
        inngest.Event(
            name="rag.query_pdf_ai",
            data={
                "question": question,
                "top_k": top_k
            }
        )
    )

    return result[0]


# ---------------- INNGEST RUN OUTPUT ----------------

def inngest_api_base():
    return os.getenv(
        "INNGEST_API_BASE",
        "http://127.0.0.1:8288/v1"
    )


def fetch_runs(event_id: str):
    url = f"{inngest_api_base()}/events/{event_id}/runs"

    response = requests.get(url, timeout=15)
    response.raise_for_status()

    return response.json().get("data", [])


def wait_for_run_output(
    event_id: str,
    timeout_s: float = 180,
    poll_interval_s: float = 1
):
    start = time.time()

    while time.time() - start < timeout_s:
        runs = fetch_runs(event_id)

        if runs:
            run = runs[0]
            status = run.get("status")

            if status in (
                "Completed",
                "Succeeded",
                "Success",
                "Finished"
            ):
                return run.get("output") or {}

            if status in ("Failed", "Cancelled"):
                raise RuntimeError(
                    f"Inngest function failed: {status}"
                )

        time.sleep(poll_interval_s)

    raise TimeoutError("Inngest function timed out.")


# ---------------- STREAMLIT UI ----------------

st.title("📄 RAG AI Assistant")

st.caption(
    "Upload your PDF documents and ask questions using AI."
)


# ---------------- UPLOAD SECTION ----------------

st.header("Upload PDF")

uploaded_file = st.file_uploader(
    "Choose a PDF document",
    type=["pdf"]
)

if st.button("Upload and Ingest PDF", disabled=uploaded_file is None):

    try:
        with st.spinner("Uploading and processing PDF..."):

            path = save_uploaded_pdf(uploaded_file)

            event_id = asyncio.run(
                send_rag_ingest_event(path)
            )

        st.success(f"Ingestion event triggered: {path.name}")
        st.info(f"Event ID: {event_id}")

    except Exception as e:
        st.error(f"PDF ingestion failed: {e}")


st.divider()


# ---------------- QUESTION SECTION ----------------

st.header("Ask Your Documents")

with st.form("rag_query_form"):

    question = st.text_input(
        "Enter your question",
        placeholder="Ask something about your PDF..."
    )

    top_k = st.number_input(
        "Number of chunks to retrieve",
        min_value=1,
        max_value=20,
        value=5
    )

    submitted = st.form_submit_button("Ask AI")


if submitted:

    if not question.strip():
        st.warning("Please enter a question.")

    else:
        try:
            with st.spinner(
                "Searching documents and generating answer..."
            ):

                event_id = asyncio.run(
                    send_rag_query_event(
                        question.strip(),
                        int(top_k)
                    )
                )

                output = wait_for_run_output(event_id)

                answer = output.get("answer", "")
                sources = output.get("sources", [])

            st.subheader("Answer")
            st.write(answer or "No answer received.")

            if sources:
                st.subheader("Sources")

                for source in sources:
                    st.write(f"- {source}")

        except Exception as e:
            st.error(f"Query failed: {e}")
