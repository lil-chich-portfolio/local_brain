import chromadb

from app.config import CHROMA_DIR, COLLECTION_NAME
from app.db.ingest import get_embedding_model


QUESTION = "Какие режимы объявления портов есть в Verilog?"

client = chromadb.PersistentClient(path=str(CHROMA_DIR))
collection = client.get_collection(COLLECTION_NAME)

embedding = get_embedding_model().embed_query(QUESTION)

result = collection.query(
    query_embeddings=[embedding],
    n_results=5,
    include=["documents", "metadatas", "distances"],
)

print(f"Всего в коллекции: {collection.count()}\n")
for i, (doc, meta, dist) in enumerate(
    zip(result["documents"][0], result["metadatas"][0], result["distances"][0]),
    start=1,
):
    print(f"--- #{i} distance={dist:.4f} source={meta.get('source')} page={meta.get('page')} ---")
    print(doc[:400].replace("\n", " "))
    print()