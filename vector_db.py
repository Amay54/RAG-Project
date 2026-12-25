#we will connect our vector database here
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

class QdrantStorage:
    def __init__(self, url= "http://localhost:6333", collection="docs",dim=384):
        self.client = QdrantClient(url=url, timeout=30)#if the connection takes more than 30s it will timeout or fail
        self.collection = collection
        if not self.client.collection_exists(self.collection):#collection is a group of vectors that are stored together in the vector database. It is used to organize and manage the vectors that are stored in the database.
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE)#distance cosine is the function used to calculate the similarity between two vectors. It is used to find the most similar documents to a given query vector.
            )#dimension is the size of the vector. It is used to specify the size of the vector that will be stored in the collection. The size of the vector should match the size of the vector that will be used for querying.
    def upsert(self, ids, vectors, payloads):
        points = [
            PointStruct(
                id=ids[i],
                vector=vectors[i],
                payload=payloads[i]
            )
            for i in range(len(ids))
        ]

        self.client.upsert(
            collection_name=self.collection,
            points=points
        )

    def search(self, query_vector, top_k=5):
        results = self.client.query_points(
         collection_name=self.collection,
         query=query_vector,
         limit=top_k,
         with_payload=True
        ).points

        context = []
        sources = set()
        for result in results:
            payload = getattr(result, "payload", None) or {}
            text = payload.get("text", "")
            source = payload.get("source", "")
            if text:
                context.append(text)
                if source:
                    sources.add(source)

        return {"context": context, "sources": list(sources)}