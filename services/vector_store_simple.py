import logging
from typing import List, Optional
from config import Config

class VectorStore:
    """Simplified vector store that stores documents in memory without ML embeddings
    This is a fallback implementation when ML libraries are not available"""
    
    def __init__(self):
        self.host = Config.MILVUS_HOST
        self.port = Config.MILVUS_PORT
        self.collection_name = Config.MILVUS_COLLECTION_NAME
        self.embedding_dim = Config.EMBEDDING_DIMENSION
        self.documents = []  # In-memory storage
        self.next_id = 1
        
    def add_documents(self, texts: List[str], document_id: int) -> List[str]:
        """Add documents to in-memory store"""
        try:
            vector_ids = []
            for i, text in enumerate(texts):
                doc_entry = {
                    "id": str(self.next_id),
                    "document_id": document_id,
                    "chunk_index": i,
                    "content": text
                }
                self.documents.append(doc_entry)
                vector_ids.append(str(self.next_id))
                self.next_id += 1
            
            logging.info(f"Added {len(texts)} documents to simple vector store")
            return vector_ids
            
        except Exception as e:
            logging.error(f"Error adding documents to simple vector store: {str(e)}")
            return []
    
    def search(self, query: str, top_k: int = 5) -> List[dict]:
        """Search for documents using simple text matching"""
        try:
            # Simple text search - look for query terms in document content
            query_lower = query.lower()
            results = []
            
            for doc in self.documents:
                content_lower = doc["content"].lower()
                # Simple scoring based on keyword matches
                score = 0
                for word in query_lower.split():
                    if word in content_lower:
                        score += content_lower.count(word)
                
                if score > 0:
                    results.append({
                        "id": doc["id"],
                        "document_id": doc["document_id"],
                        "chunk_index": doc["chunk_index"],
                        "content": doc["content"],
                        "score": score
                    })
            
            # Sort by score (higher is better) and return top_k
            results.sort(key=lambda x: x["score"], reverse=True)
            return results[:top_k]
            
        except Exception as e:
            logging.error(f"Error searching simple vector store: {str(e)}")
            return []
    
    def delete_document_vectors(self, document_id: int) -> bool:
        """Delete all vectors for a specific document"""
        try:
            original_count = len(self.documents)
            self.documents = [doc for doc in self.documents if doc["document_id"] != document_id]
            deleted_count = original_count - len(self.documents)
            
            logging.info(f"Deleted {deleted_count} vectors for document {document_id}")
            return True
            
        except Exception as e:
            logging.error(f"Error deleting document vectors: {str(e)}")
            return False
    
    def get_collection_stats(self) -> dict:
        """Get collection statistics"""
        try:
            return {
                "num_entities": len(self.documents),
                "collection_name": self.collection_name,
                "type": "simple_in_memory"
            }
        except Exception as e:
            logging.error(f"Error getting collection stats: {str(e)}")
            return {}