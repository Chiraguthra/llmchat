from pymilvus import connections, FieldSchema, CollectionSchema, DataType, Collection
from sentence_transformers import SentenceTransformer
import docx
import os

# ---------- Step 1: Read DOCX ----------
def read_docx(file_path):
    doc = docx.Document(file_path)
    text = "\n".join([para.text.strip() for para in doc.paragraphs if para.text.strip()])
    return text

document_text = read_docx(r"C:\Users\chira\Downloads\FCC-25-20A1.docx")

# ---------- Step 2: Chunking ----------
def chunk_text(text, chunk_size=300, max_chunk_length=1900):
    words = text.split()
    chunks = []
    current_chunk = []
    current_length = 0
    
    for word in words:
        word_length = len(word) + 1  # +1 for space
        if current_length + word_length > max_chunk_length and current_chunk:
            # Save current chunk and start new one
            chunks.append(" ".join(current_chunk))
            current_chunk = [word]
            current_length = word_length
        else:
            current_chunk.append(word)
            current_length += word_length
            
        # If we've reached the word limit, save chunk
        if len(current_chunk) >= chunk_size:
            chunks.append(" ".join(current_chunk))
            current_chunk = []
            current_length = 0
    
    # Add remaining words as final chunk
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    
    return chunks

# chunks = chunk_text(document_text)

# # ---------- Step 3: Embedding ----------
# model = SentenceTransformer("all-MiniLM-L6-v2")  # 384-dim
# embeddings = model.encode(chunks).tolist()

# # ---------- Step 4: Connect to Milvus ----------
# MILVUS_HOST = os.environ.get("MILVUS_HOST", "localhost")
# MILVUS_PORT = os.environ.get("MILVUS_PORT", "19530")
# MILVUS_COLLECTION_NAME = "fcc_reference"
# connections.connect(MILVUS_COLLECTION_NAME, host=MILVUS_HOST, port=MILVUS_PORT)

# # ---------- Step 5: Create collection ----------
# collection_name = "fcc_reference"

# fields = [
#     FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
#     FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=384),
#     FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=2000)
# ]
# schema = CollectionSchema(fields, description="FCC reference document")
# collection = Collection(name=collection_name, schema=schema)

# # ---------- Step 6: Insert into Milvus ----------
# data = [
#     embeddings,  # vectors
#     chunks       # original text
# ]
# # Milvus requires a list-of-columns format
# collection.insert([[None]*len(chunks), embeddings, chunks])

# collection.flush()

# print(f"Inserted {len(chunks)} chunks into {collection_name}.")

# ---------- Step 7: Search Function ----------
def search_milvus(query, model, collection, threshold=0.9, top_k=3):
    query_vec = model.encode([query]).tolist()
    search_params = {"metric_type": "COSINE", "params": {"nprobe": 10}}
    
    # Ensure collection is loaded before searching
    try:
        collection.load()
    except Exception as e:
        print(f"Warning: could not load collection before search: {e}")

    # Ensure an index exists for the vector field before searching
    try:
        existing_indexes = getattr(collection, "indexes", [])
        if not existing_indexes:
            index_params = {
                "index_type": "IVF_FLAT",
                "metric_type": "COSINE",
                "params": {"nlist": 1024}
            }
            print("Creating index on 'vector' field before search...")
            collection.create_index("vector", index_params)
            collection.load()
    except Exception as e:
        print(f"Warning: could not ensure index before search: {e}")

    results = collection.search(
        data=query_vec,
        anns_field="vector",
        param=search_params,
        limit=top_k,
        output_fields=["text"]
    )
    
    matches = []
    for hit in results[0]:
        if hit.distance >= threshold:  # cosine similarity check
            matches.append({"score": hit.distance, "text": hit.entity.get("text")})
    return matches

# ---------- Step 8: Example Query ----------
# query_text = "What are the FCC regulations about broadband?"
# matched_results = search_milvus(query_text, threshold=0.9)

# if matched_results:
#     print("Match found:")
#     for m in matched_results:
#         print(f"[{m['score']:.2f}] {m['text']}")
# else:
#     print("No match with >=90% similarity.")


if __name__ == "__main__":
    # FCC document path
    # fcc_document_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "uploads", "4a9cd579-2d2c-4781-8419-bada90d1d87f_FCC-25-20A1.docx")
    fcc_document_path = r"C:\Users\chira\Downloads\FCC-25-22A1.docx"
    print(f"Processing FCC document: {fcc_document_path}")
    
    # Check if file exists
    if not os.path.exists(fcc_document_path):
        print(f"Error: File not found at {fcc_document_path}")
        exit(1)
    
    # Step 1: Read the FCC document
    print("Step 1: Reading FCC document...")
    document_text = read_docx(fcc_document_path)
    print(f"Document loaded successfully. Length: {len(document_text)} characters")
    
    # Step 2: Chunk the document
    print("Step 2: Chunking document...")
    chunks = chunk_text(document_text)
    print(f"Created {len(chunks)} chunks")
    
    # Step 3: Generate embeddings
    print("Step 3: Generating embeddings...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(chunks).tolist()
    print(f"Generated embeddings for {len(embeddings)} chunks")
    
    # Step 4: Connect to Milvus
    print("Step 4: Connecting to Milvus...")
    MILVUS_HOST = os.environ.get("MILVUS_HOST", "localhost")
    MILVUS_PORT = os.environ.get("MILVUS_PORT", "19530")
    connection_alias = "default"
    
    try:
        # Disconnect any existing connections first
        connections.disconnect(connection_alias)
        # Connect to Milvus
        connections.connect(connection_alias, host=MILVUS_HOST, port=MILVUS_PORT)
        print(f"Connected to Milvus at {MILVUS_HOST}:{MILVUS_PORT}")
    except Exception as e:
        print(f"Error connecting to Milvus: {e}")
        exit(1)
    
    # Step 5: Create collection
    print("Step 5: Creating/checking collection...")
    collection_name = "fcc_reference"
    
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=384),
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=3000)
    ]
    schema = CollectionSchema(fields, description="FCC reference document")
    
    try:
        # First check if collection exists
        from pymilvus import utility
        if utility.has_collection(collection_name):
            print(f"Collection '{collection_name}' already exists, using it...")
            collection = Collection(name=collection_name, using=connection_alias)
        else:
            print(f"Creating new collection '{collection_name}'...")
            collection = Collection(name=collection_name, schema=schema, using=connection_alias)
        print(f"Collection '{collection_name}' ready")
    except Exception as e:
        print(f"Error with collection: {e}")
        exit(1)
    
    # Step 6: Insert data into Milvus
    print("Step 6: Inserting data into Milvus...")
    try:
        # Validate chunk lengths before insertion
        max_length = 3000
        valid_chunks = []
        valid_embeddings = []
        
        for i, chunk in enumerate(chunks):
            if len(chunk) <= max_length:
                valid_chunks.append(chunk)
                valid_embeddings.append(embeddings[i])
            else:
                print(f"Warning: Chunk {i} exceeds max length ({len(chunk)} chars), truncating...")
                truncated_chunk = chunk[:max_length-3] + "..."
                valid_chunks.append(truncated_chunk)
                valid_embeddings.append(embeddings[i])
        
        print(f"Inserting {len(valid_chunks)} valid chunks...")
        
        # Milvus requires a list-of-columns format
        # Since id is auto-generated, we only need to pass vector and text
        collection.insert([valid_embeddings, valid_chunks])
        collection.flush()
        print(f"Successfully inserted {len(valid_chunks)} chunks into {collection_name}")

        # Ensure index exists after inserting embeddings
        try:
            existing_indexes = getattr(collection, "indexes", [])
            if not existing_indexes:
                index_params = {
                    "index_type": "IVF_FLAT",
                    "metric_type": "COSINE",
                    "params": {"nlist": 1024}
                }
                print("Creating index on 'vector' field after insert...")
                collection.create_index("vector", index_params)
            # Load collection to make it ready for search
            collection.load()
            print("Collection loaded with index for searching.")
        except Exception as index_e:
            print(f"Error ensuring index after insert: {index_e}")
    except Exception as e:
        print(f"Error inserting data: {e}")
        exit(1)
    
    # Step 7: Test search functionality
    print("Step 7: Testing search functionality...")
    query_text = "What are the FCC regulations about broadband?"
    print(f"Testing query: '{query_text}'")
    
    try:
        matched_results = search_milvus(query_text, model, collection, threshold=0.9)
        
        if matched_results:
            print("Match found:")
            for i, m in enumerate(matched_results, 1):
                print(f"{i}. [{m['score']:.2f}] {m['text'][:100]}...")
        else:
            print("No match with >=90% similarity.")
    except Exception as e:
        print(f"Error during search test: {e}")
    
    print("FCC document processing completed successfully!")
