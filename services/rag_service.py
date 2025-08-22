import logging
from typing import Tuple, Optional
from services.vector_store import VectorStore
from services.llm_service import LLMService
from config import Config
from pymilvus import connections, Collection
from sentence_transformers import SentenceTransformer

class RAGService:
    def __init__(self):
        self.vector_store = VectorStore()
        self.llm_service = LLMService()
        self.max_context_length = Config.MAX_CONTEXT_LENGTH
    
    def generate_response(self, user_question: str) -> Tuple[str, Optional[str]]:
        """Generate response using RAG pipeline"""
        try:
            # Retrieve relevant context
            print(f"User question: {user_question}")
            context = self._retrieve_context(user_question)
            print(f"Retrieved context: {context[:1000] if context else 'None'}")
            
            # Generate response using LLM
            response = self.llm_service.generate_response(user_question, context or "")
            
            if response:
                return response, context
            else:
                # Fallback response if LLM fails
                fallback_response = self._generate_fallback_response(user_question, context)
                return fallback_response, context
                
        except Exception as e:
            logging.error(f"Error in RAG pipeline: {str(e)}")
            return self._generate_error_response(), None
    
    def _retrieve_context(self, query: str) -> Optional[str]:
        """Retrieve relevant context from vector store"""
        try:
            # Search for similar documents
            print(f"Searching vector store for query: {query}")
            results = self.vector_store.search(query, top_k=10)
            # Also search crawler collection if available
            crawler_chunks = self._search_crawler_collection(query, top_k=10)
            # Merge results
            if crawler_chunks:
                results.extend(crawler_chunks)
            # Filter to only keep chunks with match >= 80%
            filtered_results = [r for r in results if r.get("score", 0) >= 0.3]
            # Sort by score descending (higher match first)
            filtered_results.sort(key=lambda r: r.get("score", 0), reverse=True)
            print(f"Found {len(filtered_results)} chunks with >=30% match")
            if not filtered_results:
                return None
            
            # Combine relevant chunks into context
            context_chunks = []
            total_length = 0
            
            for result in filtered_results:
                content = result.get("content", "")
                if content and total_length + len(content) < self.max_context_length:
                    context_chunks.append(content)
                    total_length += len(content)
                else:
                    break
            
            if context_chunks:
                return "\n\n".join(context_chunks)
            else:
                return None
                
        except Exception as e:
            logging.error(f"Error retrieving context: {str(e)}")
            return None

    def _search_crawler_collection(self, query: str, top_k: int = 5) -> list:
        """Search the crawler's Milvus collection and return list of dicts with 'content' and 'score'."""
        try:
            collection_name = Config.MILVUS_CRAWLER_COLLECTION_NAME
            if not collection_name:
                return []
            # Connect and open collection lazily
            try:
                connections.connect("default", host=Config.MILVUS_HOST, port=Config.MILVUS_PORT)
            except Exception:
                pass
            coll = Collection(collection_name)
            try:
                coll.load()
            except Exception:
                pass
            model = SentenceTransformer(Config.EMBEDDING_MODEL)
            query_vec = model.encode([query])
            params = {"metric_type": "COSINE", "params": {"ef": 64}}
            search_res = coll.search(
                query_vec,
                anns_field="embedding",
                param=params,
                limit=top_k,
                output_fields=["text", "title", "url", "section_path"]
            )
            docs = []
            for hits in search_res:
                for hit in hits:
                    text = hit.entity.get("text") or ""
                    title = hit.entity.get("title") or ""
                    url = hit.entity.get("url") or ""
                    section = hit.entity.get("section_path") or ""
                    content = f"{title} — {section}\nSource: {url}\n\n{text}".strip()
                    docs.append({
                        "content": content,
                        "score": float(hit.score)
                    })
            return docs
        except Exception as e:
            logging.warning(f"Crawler collection search skipped: {e}")
            return []
    
    def _generate_fallback_response(self, question: str, context: Optional[str]) -> str:
        """Generate fallback response when LLM is unavailable"""
        if context:
            return f"""I found some relevant information in the documents, but I'm unable to generate a complete response right now. Here's what I found:

{context[:500]}...

Please try again later or rephrase your question."""
        else:
            return """I'm sorry, but I'm unable to process your question right now. This could be because:

1. The language model service is unavailable
2. No relevant information was found in the uploaded documents
3. There was a technical issue

Please try again later or contact support if the problem persists."""
    
    def _generate_error_response(self) -> str:
        """Generate error response when system fails"""
        return """I apologize, but I encountered an error while processing your request. Please try again later or contact support if the problem persists."""
    
    def health_check(self) -> dict:
        """Check health of RAG components"""
        try:
            # Check vector store
            vector_stats = self.vector_store.get_collection_stats()
            vector_healthy = bool(vector_stats)
            
            # Check LLM service
            llm_healthy = self.llm_service.check_model_availability()
            
            return {
                "vector_store": {
                    "healthy": vector_healthy,
                    "stats": vector_stats
                },
                "llm_service": {
                    "healthy": llm_healthy,
                    "model": Config.OLLAMA_MODEL
                },
                "overall_healthy": vector_healthy and llm_healthy
            }
            
        except Exception as e:
            logging.error(f"Error in health check: {str(e)}")
            return {
                "vector_store": {"healthy": False},
                "llm_service": {"healthy": False},
                "overall_healthy": False,
                "error": str(e)
            }
