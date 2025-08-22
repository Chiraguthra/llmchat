import logging
from typing import List, Optional
from pymilvus import connections, Collection, CollectionSchema, FieldSchema, DataType, utility
from sentence_transformers import SentenceTransformer
from config import Config

class VectorStore:
    def __init__(self):
        self.host = Config.MILVUS_HOST
        self.port = Config.MILVUS_PORT
        self.collection_name = Config.MILVUS_COLLECTION_NAME
        self.embedding_dim = Config.EMBEDDING_DIMENSION
        self.model = SentenceTransformer(Config.EMBEDDING_MODEL)
        self.collection = None
        self._initialize_connection()
        print("came to vectorstore initialize")
    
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
                # Ensure index exists for the embedding field on existing collection
                try:
                    indexes = getattr(self.collection, "indexes", [])
                    if not indexes:
                        index_params = {
                            "index_type": "IVF_FLAT",
                            "metric_type": "L2",
                            "params": {"nlist": 1024}
                        }
                        self.collection.create_index("embedding", index_params)
                        logging.info(f"Created missing index on collection {self.collection_name}")
                except Exception as index_error:
                    logging.warning(f"Could not verify/create index on {self.collection_name}: {index_error}")
            else:
                # Create collection schema
                fields = [
                    FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
                    FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=384),
                    FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=3000)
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
            # Ensure index exists and collection is loaded before searching
            try:
                indexes = getattr(self.collection, "indexes", [])
                if not indexes:
                    index_params = {
                        "index_type": "IVF_FLAT",
                        "metric_type": "COSINE",
                        "params": {"nlist": 1024}
                    }
                    self.collection.create_index("embedding", index_params)
                    logging.info(f"Created missing index on collection {self.collection_name} before search")
            except Exception as index_error:
                logging.warning(f"Could not verify/create index before search on {self.collection_name}: {index_error}")
            try:
                self.collection.load()
            except Exception as load_error:
                logging.warning(f"Could not load collection before search: {load_error}")

            # Generate query embedding
            query_embedding = self.model.encode([query])
            
            # Search parameters
            search_params = {
                "metric_type": "COSINE",
                "params": {"nprobe": 10}
            }
            
            # Perform search
            results = self.collection.search(
                query_embedding,
                anns_field="vector",
                param=search_params,
                limit=top_k,
                output_fields=["text"]
            )
            
            # Process results
            documents = []
            for hits in results:
                for hit in hits:
                    print(f"Hit id: {hit.id}, score: {hit.score}")
                    documents.append({
                        "id": hit.id,
                        "document_id": hit.entity.get("document_id"),
                        "chunk_index": hit.entity.get("chunk_index"),
                        "content": hit.entity.get("text"),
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
            # Get collection statistics using the correct Milvus API
            from pymilvus import utility
            stats = utility.get_collection_stats(self.collection_name)
            return {
                "num_entities": stats.get("row_count", 0),
                "collection_name": self.collection_name
            }
        except Exception as e:
            logging.error(f"Error getting collection stats: {str(e)}")
            return {}
    
    def get_all_documents(self) -> List[dict]:
        """Get all documents from vector store with their chunks"""
        try:
            # Query all documents from Milvus with a large limit
            # Using a large limit instead of trying to get exact count
            results = self.collection.query(
                expr="",  # Empty expression to get all documents
                output_fields=["document_id", "chunk_index", "content"],
                limit=10000  # Use a large limit to get all documents
            )
            
            if not results:
                logging.info("No documents found in vector store")
                return []
            
            # Group by document_id
            documents = {}
            for result in results:
                doc_id = result.get("document_id")
                if doc_id not in documents:
                    documents[doc_id] = {
                        "document_id": doc_id,
                        "chunks": [],
                        "chunk_count": 0,
                        "total_content_length": 0
                    }
                
                chunk_data = {
                    "chunk_index": result.get("chunk_index"),
                    "content": result.get("content"),
                    "content_length": len(result.get("content", ""))
                }
                documents[doc_id]["chunks"].append(chunk_data)
                documents[doc_id]["chunk_count"] += 1
                documents[doc_id]["total_content_length"] += chunk_data["content_length"]
            
            # Convert to list and sort by document_id
            document_list = list(documents.values())
            document_list.sort(key=lambda x: x["document_id"])
            
            logging.info(f"Retrieved {len(document_list)} documents from vector store")
            return document_list
            
        except Exception as e:
            logging.error(f"Error getting all documents from vector store: {str(e)}")
            return []
    
    def get_all_collections_documents(self) -> List[dict]:
        """Get all documents from all available collections in Milvus"""
        try:
            from pymilvus import utility, Collection
            all_documents = []
            
            # Get all collection names
            collection_names = utility.list_collections()
            logging.info(f"Found collections: {collection_names}")
            
            for collection_name in collection_names:
                try:
                    # Get collection
                    collection = Collection(name=collection_name)
                    
                    # Try to load collection (skip if it fails)
                    try:
                        collection.load()
                    except Exception as load_error:
                        logging.warning(f"Could not load collection {collection_name}: {load_error}")
                        continue
                    
                    # Get collection schema to understand the fields
                    schema = collection.schema
                    field_names = [field.name for field in schema.fields]
                    logging.info(f"Collection {collection_name} has fields: {field_names}")
                    
                    # Determine which fields to query based on available fields
                    output_fields = []
                    if "document_id" in field_names:
                        output_fields.append("document_id")
                    if "chunk_index" in field_names:
                        output_fields.append("chunk_index")
                    if "content" in field_names:
                        output_fields.append("content")
                    elif "text" in field_names:
                        output_fields.append("text")
                    
                    if not output_fields:
                        logging.warning(f"No recognizable fields found in collection {collection_name}")
                        continue
                    
                    # Query documents from this collection
                    try:
                        results = collection.query(
                            expr="",
                            output_fields=output_fields,
                            limit=10000
                        )
                        
                        if results:
                            # Group by document_id or create unique IDs for collections without document_id
                            documents = {}
                            for result in results:
                                # Create a unique identifier for this document
                                if "document_id" in result:
                                    doc_id = f"{collection_name}_{result['document_id']}"
                                else:
                                    # Use chunk index or create a hash
                                    chunk_idx = result.get("chunk_index", 0)
                                    doc_id = f"{collection_name}_{chunk_idx}"
                                
                                if doc_id not in documents:
                                    documents[doc_id] = {
                                        "document_id": doc_id,
                                        "collection_name": collection_name,
                                        "chunks": [],
                                        "chunk_count": 0,
                                        "total_content_length": 0
                                    }
                                
                                # Get content from available fields
                                content = result.get("content") or result.get("text", "")
                                
                                chunk_data = {
                                    "chunk_index": result.get("chunk_index", 0),
                                    "content": content,
                                    "content_length": len(content)
                                }
                                documents[doc_id]["chunks"].append(chunk_data)
                                documents[doc_id]["chunk_count"] += 1
                                documents[doc_id]["total_content_length"] += chunk_data["content_length"]
                            
                            # Add documents from this collection to the main list
                            collection_docs = list(documents.values())
                            all_documents.extend(collection_docs)
                            
                            logging.info(f"Retrieved {len(collection_docs)} documents from collection {collection_name}")
                        
                    except Exception as query_error:
                        logging.warning(f"Error querying collection {collection_name}: {query_error}")
                        continue
                        
                except Exception as e:
                    logging.warning(f"Error accessing collection {collection_name}: {e}")
                    continue
            
            # Sort all documents by collection name and document_id
            all_documents.sort(key=lambda x: (x["collection_name"], x["document_id"]))
            
            logging.info(f"Retrieved total of {len(all_documents)} documents from all collections")
            return all_documents
            
        except Exception as e:
            logging.error(f"Error getting all collections documents: {str(e)}")
            return []
    
    def get_document_summary(self) -> List[dict]:
        """Get summary of all documents in vector store"""
        try:
            all_docs = self.get_all_collections_documents()
            summary = []
            
            for doc in all_docs:
                # Get first chunk content for preview
                first_chunk = doc["chunks"][0]["content"] if doc["chunks"] else ""
                preview = first_chunk[:200] + "..." if len(first_chunk) > 200 else first_chunk
                
                summary.append({
                    "document_id": doc["document_id"],
                    "collection_name": doc.get("collection_name", "unknown"),
                    "chunk_count": doc["chunk_count"],
                    "total_content_length": doc["total_content_length"],
                    "preview": preview,
                    "source": "milvus"  # Indicate this came from Milvus
                })
            
            return summary
            
        except Exception as e:
            logging.error(f"Error getting document summary: {str(e)}")
            return []
