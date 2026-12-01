import json
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"
COLLECTION_NAME = "carevoice_faqs"
DB_PATH = "qdrant_db"


def main() -> None:
    faqs = json.loads(Path("data/faqs_50.json").read_text(encoding="utf-8"))
    print(f"Loaded {len(faqs)} FAQ entries. Loading embedding model '{MODEL_NAME}'...")

    model = SentenceTransformer(MODEL_NAME)
    texts = [f"{item['question']} {item['answer']}" for item in faqs]
    vectors = model.encode(texts, normalize_embeddings=True)

    client = QdrantClient(path=DB_PATH)
    client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=vectors.shape[1], distance=Distance.COSINE),
    )

    points = [
        PointStruct(
            id=item["id"],
            vector=vec.tolist(),
            payload=item,
        )
        for item, vec in zip(faqs, vectors)
    ]
    client.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"Stored {len(points)} FAQ vectors (dim={vectors.shape[1]}) in Qdrant at '{DB_PATH}/'.")


if __name__ == "__main__":
    main()