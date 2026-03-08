import chromadb
from sentence_transformers import SentenceTransformer

# Připojení
client = chromadb.PersistentClient(path="rag_database")
collection = client.get_collection("fai_utb")
model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2")

# Hledej přímo "omluvenka"
query = "omluvenka přijímací řízení"
query_embedding = model.encode([query]).tolist()

results = collection.query(
    query_embeddings=query_embedding,
    n_results=10,
    include=['documents', 'metadatas', 'distances']
)

print("Výsledky pro 'omluvenka přijímací řízení':\n")
for i, (doc, meta, dist) in enumerate(zip(
    results['documents'][0],
    results['metadatas'][0],
    results['distances'][0]
)):
    print(f"--- {i+1}. (distance: {dist:.3f}) ---")
    print(f"Title: {meta.get('title', 'N/A')}")
    print(f"URL: {meta.get('url', 'N/A')}")
    print(f"Text: {doc[:200]}...")
    print()