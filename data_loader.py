#we will use lallma index to load the pdf and embbed them

from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# Initialize embedding model
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384

embed_model = HuggingFaceEmbedding(
    model_name=EMBED_MODEL
)

# Initialize text splitter
splitter = SentenceSplitter(
    chunk_size=1000,
    chunk_overlap=200
)


def load_and_chunk_pdf(path: str):
    # Load PDF
    reader = PDFReader()
    documents = reader.load_data(file=path)

    # Split PDF into chunks
    chunks = splitter.get_nodes_from_documents(documents)

    # Generate embeddings for every chunk
    for chunk in chunks:
        embedding = embed_model.get_text_embedding(
            chunk.get_content()
        )
        chunk.embedding = embedding

    return chunks

