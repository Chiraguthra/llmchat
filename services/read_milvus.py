from pymilvus import connections, list_collections, Collection, utility
import os
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to Milvus
MILVUS_HOST = os.environ.get("MILVUS_HOST", "localhost")
MILVUS_PORT = os.environ.get("MILVUS_PORT", "19530")
connection_alias = "default"
connections.connect(connection_alias, host=MILVUS_HOST, port=MILVUS_PORT)

# collection = Collection('fcc_reference')
# collection.load()
# query = "What are FCC broadband regulations?"
# query_vector = model.encode([query]).tolist()
# search_params = {
#                 "metric_type": "COSINE",
#                 "params": {"nprobe": 10}
#             }
# results = collection.search(
#                 data=query_vector,
#                 anns_field="vector",
#                 param=search_params,
#                 limit=5,
#                 output_fields=["text"]
            # )
            
# Process results
# documents = []
# for hits in results:
#     # print(f"Hits: {hits}")
#     for hit in hits:
#         # print(f"Hit: {hit}")
#         documents.append({
#             "id": hit.id,
#             "document_id": hit.entity.get("document_id"),
#             "chunk_index": hit.entity.get("chunk_index"),
#             "content": hit.entity.get("text"),
#             "score": hit.score
#         })
# print(documents)

# collection_name = "search"
# utility.drop_collection(collection_name)


# # 1️⃣ List all collections
collections = list_collections()
print("Collections in Milvus:")
for c in collections:
    print(" -", c)

# # 2️⃣ Show stats for each collection
for c in collections:
    collection = Collection(c)
    collection.load()  # make sure it's loaded into memory
    stats = collection.num_entities
    print(f"\nCollection: {c}")
    print(f"Total documents/chunks: {stats}")

#     # # 3️⃣ Preview first 3 stored rows
#     results = collection.query(expr="", output_fields=["*"], limit=3)
#     for idx, row in enumerate(results, start=1):
#         print(f" Row {idx}: {row}")
