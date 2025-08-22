import os

class Config:
    # Milvus Configuration
    MILVUS_HOST = os.environ.get("MILVUS_HOST", "localhost")
    MILVUS_PORT = os.environ.get("MILVUS_PORT", "19530")
    MILVUS_COLLECTION_NAME = "fcc_reference"
    # Separate collection used by the web crawler
    MILVUS_CRAWLER_COLLECTION_NAME = os.environ.get("MILVUS_CRAWLER_COLLECTION", "web_chunks")
    
    # Ollama Configuration
    OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "localhost")
    OLLAMA_PORT = os.environ.get("OLLAMA_PORT", "11434")
    OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "dolphin-mistral")
    
    # Embedding Model Configuration
    EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    EMBEDDING_DIMENSION = 384  # Dimension for all-MiniLM-L6-v2
    # Optional: seeds for crawler (comma-separated URLs)
    CRAWLER_SEEDS = os.environ.get("CRAWLER_SEEDS", "").strip()
    
    # Document Processing Configuration
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    MAX_CONTEXT_LENGTH = 4000
    
    # Rate Limiting
    RATE_LIMIT_REQUESTS = 60
    RATE_LIMIT_WINDOW = 60  # seconds
