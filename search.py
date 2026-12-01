import argparse
import json
from pathlib import Path

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"
COLLECTION_NAME = "carevoice_faqs"
DB_PATH = "qdrant_db"


def search_faqs(
    client: QdrantClient,
    model: SentenceTransformer,
    query: str,
    top_k: int = 3,
) -> list[dict]:
    query_vec = model.encode(query, normalize_embeddings=True).tolist()
    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vec,
        limit=top_k,
    )
    results = []
    for hit in response.points:
        results.append({
            "id": hit.id,
            "score": round(float(hit.score), 4),
            "question": hit.payload["question"],
            "answer": hit.payload["answer"],
        })
    return results


def run_eval(client: QdrantClient, model: SentenceTransformer, top_k: int = 3) -> None:
    queries = json.loads(Path("data/test_queries_10.json").read_text(encoding="utf-8"))
    hits = 0

    print(f"Running evaluation on {len(queries)} test queries (top_k={top_k})...\n")
    for idx, item in enumerate(queries, start=1):
        q = item["query"]
        expected_id = item["expected_id"]
        results = search_faqs(client, model, q, top_k=top_k)
        retrieved_ids = [r["id"] for r in results]
        matched = expected_id in retrieved_ids
        if matched:
            hits += 1

        status = "HIT " if matched else "MISS"
        print(f"[{idx:02d}] {status} | Query: {q}")
        print(f"     Expected ID: {expected_id} | Top-{top_k} IDs: {retrieved_ids} (top1='{results[0]['question']}', score={results[0]['score']})")

    hit_rate = (hits / len(queries)) * 100
    print(f"\nhit-rate@{top_k} = {hits}/{len(queries)} ({hit_rate:.1f}%)")


def main() -> None:
    parser = argparse.ArgumentParser(description="CareVoice Semantic FAQ Search (Qdrant + Sentence-Transformers)")
    parser.add_argument("--query", type=str, help="Single question to search")
    parser.add_argument("--top-k", type=int, default=3, help="Number of top results to return")
    parser.add_argument("--eval", action="store_true", help="Evaluate hit-rate@k across 10 test queries")
    args = parser.parse_args()

    model = SentenceTransformer(MODEL_NAME)
    client = QdrantClient(path=DB_PATH)

    if args.eval or not args.query:
        run_eval(client, model, top_k=args.top_k)
    else:
        results = search_faqs(client, model, args.query, top_k=args.top_k)
        print(f"\nTop-{args.top_k} matches for: '{args.query}'\n")
        for rank, r in enumerate(results, start=1):
            print(f"{rank}. [ID {r['id']}] (score={r['score']}) {r['question']}")
            print(f"   -> {r['answer']}\n")


if __name__ == "__main__":
    main()