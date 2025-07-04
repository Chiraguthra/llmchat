import logging
from typing import Tuple, Optional
from services.vector_store_simple import VectorStore
from services.llm_service import LLMService
from config import Config

class RAGService:
    def __init__(self):
        self.vector_store = VectorStore()
        self.llm_service = LLMService()
        self.max_context_length = Config.MAX_CONTEXT_LENGTH
    
    def generate_response(self, user_question: str) -> Tuple[str, Optional[str]]:
        """Generate response using RAG pipeline"""
        try:
            # Retrieve relevant context
            context = self._retrieve_context(user_question)
            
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
            results = self.vector_store.search(query, top_k=5)
            
            if not results:
                return None
            
            # Combine relevant chunks into context
            context_chunks = []
            total_length = 0
            
            for result in results:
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
