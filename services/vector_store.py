import logging
from typing import List, Optional
# from pymilvus import connections, Collection, CollectionSchema, FieldSchema, DataType, utility
# from sentence_transformers import SentenceTransformer
from config import Config

class VectorStore:
    def __init__(self):
        self.host = Config.MILVUS_HOST
        self.port = Config.MILVUS_PORT
        self.collection_name = Config.MILVUS_COLLECTION_NAME
        self.embedding_dim = Config.EMBEDDING_DIMENSION
        # self.model = SentenceTransformer(Config.EMBEDDING_MODEL)
        self.collection = None
        # self._initialize_connection()
    
    def _initialize_connection(self):
        """Initialize connection to Milvus"""
        try:
            connections.connect("default", host=self.host, port=self.port)
            self._create_collection()
            logging.info("Connected to Milvus successfully")
        except Exception as e:
            logging.error(f"Error connecting to Milvus: {str(e)}")
            raise
    
    def _create_collection(self):
        """Create collection if it doesn't exist"""
        try:
            # Check if collection exists
            if utility.has_collection(self.collection_name):
                self.collection = Collection(self.collection_name)
                logging.info(f"Collection {self.collection_name} already exists")
            else:
                # Create collection schema
                fields = [
                    FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
                    FieldSchema(name="document_id", dtype=DataType.INT64),
                    FieldSchema(name="chunk_index", dtype=DataType.INT64),
                    FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535),
                    FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.embedding_dim)
                ]
                
                schema = CollectionSchema(fields, "Document embeddings collection")
                self.collection = Collection(self.collection_name, schema)
                
                # Create index
                index_params = {
                    "index_type": "IVF_FLAT",
                    "metric_type": "L2",
                    "params": {"nlist": 1024}
                }
                self.collection.create_index("embedding", index_params)
                logging.info(f"Created collection {self.collection_name}")
            
            # Load collection
            self.collection.load()
            
        except Exception as e:
            logging.error(f"Error creating collection: {str(e)}")
            raise
    
    def add_documents(self, texts: List[str], document_id: int) -> List[str]:
        """Add documents to vector store"""
        try:
            # Generate embeddings
            embeddings = self.model.encode(texts)
            
            # Prepare data for insertion
            data = [
                [document_id] * len(texts),  # document_id
                list(range(len(texts))),     # chunk_index
                texts,                       # content
                embeddings.tolist()          # embedding
            ]
            
            # Insert data
            result = self.collection.insert(data)
            
            # Get inserted IDs
            vector_ids = [str(id) for id in result.primary_keys]
            
            logging.info(f"Added {len(texts)} documents to vector store")
            return vector_ids
            
        except Exception as e:
            logging.error(f"Error adding documents to vector store: {str(e)}")
            return []
    
    def search(self, query: str, top_k: int = 5) -> List[dict]:
        """Search for similar documents"""
        try:
            # Generate query embedding
            query_embedding = self.model.encode([query])
            
            # Search parameters
            search_params = {
                "metric_type": "L2",
                "params": {"nprobe": 10}
            }
            
            # Perform search
            results = self.collection.search(
                query_embedding,
                "embedding",
                search_params,
                limit=top_k,
                output_fields=["document_id", "chunk_index", "content"]
            )
            
            # Process results
            documents = []
            for hits in results:
                for hit in hits:
                    documents.append({
                        "id": hit.id,
                        "document_id": hit.entity.get("document_id"),
                        "chunk_index": hit.entity.get("chunk_index"),
                        "content": hit.entity.get("content"),
                        "score": hit.score
                    })
            
            return documents
            
        except Exception as e:
            logging.error(f"Error searching vector store: {str(e)}")
            return []
    
    def delete_document_vectors(self, document_id: int) -> bool:
        """Delete all vectors for a specific document"""
        try:
            # Delete by document_id
            expr = f"document_id == {document_id}"
            self.collection.delete(expr)
            
            logging.info(f"Deleted vectors for document {document_id}")
            return True
            
        except Exception as e:
            logging.error(f"Error deleting document vectors: {str(e)}")
            return False
    
    def get_collection_stats(self) -> dict:
        """Get collection statistics"""
        try:
            stats = self.collection.get_stats()
            return {
                "num_entities": stats.get("row_count", 0),
                "collection_name": self.collection_name
            }
        except Exception as e:
            logging.error(f"Error getting collection stats: {str(e)}")
            return {}
