import uuid
import logging
import json
from pathlib import Path
from tqdm import tqdm
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from fastembed import TextEmbedding
from qdrant_client import QdrantClient,models
from qdrant_client.http.models import Distance, VectorParams
from dotenv import load_dotenv
import os
from qdrant_client import QdrantClient
load_dotenv()
COLLECTION_NAME = os.environ.get("COLLECTION_NAME", "sustainable-eating-kb2")
QDRANT_URL = os.environ.get("QDRANT_URL")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY")

def recursive_chunks(text):
    """Sentence-aware chunking: respects sentence boundaries"""
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return splitter.split_text(text)

def main():
    qdrant_client = QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY)

    qdrant_client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            # Named dense vector for jinaai/jina-embeddings-v2-small-en
            "jina-small": models.VectorParams(
                size=512,
                distance=models.Distance.COSINE,
            ),
        },
        sparse_vectors_config={
            "bm25": models.SparseVectorParams(
                modifier=models.Modifier.IDF,
            )
        }
    )
    encoder = SentenceTransformer("all-MiniLM-L6-v2")
    data = 'data.json'
    with open(data, 'r', encoding='utf-8') as f:
        documents = json.load(f)   
    points = []
    idx = 0

    for doc_type in documents:
        for doc_id,doc in enumerate(documents[doc_type]):
            meta = {'doc_id':doc['doc_id'], 'source':doc['source'], 'doc_type':doc_type}
            for chunk_id,chunk in enumerate(recursive_chunks(doc['content'])):
                points.append(models.PointStruct(
                    id=idx,
                    vector={
                        "jina-small": models.Document(
                            text=chunk,
                            model="jinaai/jina-embeddings-v2-small-en",
                        ),
                        "bm25": models.Document(
                            text=chunk, 
                            model="Qdrant/bm25",
                        ),
                    },
                    payload={**meta, "chunk": chunk, "chunk_idx":chunk_id, "length":len(chunk), "chunking": "recursive"}
                ))
                idx += 1

    batch_size = 500
    for i in tqdm(range(0, len(points), batch_size), desc="Uploading to Qdrant"):
        qdrant_client.upsert(
            collection_name=COLLECTION_NAME,
            points=points[i:i + batch_size]
        )
    print(f"Uploaded {len(points)} chunks to Qdrant collection '{COLLECTION_NAME}'.")


if __name__ == "__main__":
    main()