import requests
import json
import logging
from typing import Optional
from config import Config

class LLMService:
    def __init__(self):
        self.host = Config.OLLAMA_HOST
        self.port = Config.OLLAMA_PORT
        self.model = Config.OLLAMA_MODEL
        self.base_url = f"http://{self.host}:{self.port}"
    
    def generate_response(self, prompt: str, context: str = "") -> Optional[str]:
        """Generate response using Ollama"""
        try:
            # Prepare the prompt with context
            print(f"Generating response for prompt: {prompt}")
            print(f"Using context: {context[:100] if context else 'None'}")
            #context = None ## this is a temporary fix to avoid context being passed.. to be removed later
            full_prompt = self._prepare_prompt(prompt, context)
            print(f"Full prompt prepared: {full_prompt[:100]}...")  # Log first 100 characters
            
            # Make request to Ollama
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": full_prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.7,
                        "max_tokens": 1000
                    }
                },
                timeout=300
            )
            
            if response.status_code == 200:
                result = response.json()
                return result.get("response", "").strip()
            else:
                logging.error(f"Ollama API error: {response.status_code} - {response.text}")
                return None
                
        except requests.RequestException as e:
            logging.error(f"Error connecting to Ollama: {str(e)}")
            return None
        except Exception as e:
            logging.error(f"Error generating response: {str(e)}")
            return None
    
    def _prepare_prompt(self, user_question: str, context: str) -> str:
        """Prepare prompt with context for RAG"""
        if context:
            prompt = f"""You are a helpful assistant. Answer from the following context and user question:

Context:
{context}

Question: {user_question}

Answer:"""
        else:
            prompt = f"""You are a helpful assistant. Answer the following question:

Question: {user_question}

Answer:"""
        
        return prompt
    
    def check_model_availability(self) -> bool:
        """Check if the specified model is available"""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=10)
            if response.status_code == 200:
                models = response.json().get("models", [])
                for model in models:
                    if model.get("name") == self.model:
                        return True
            return False
        except Exception as e:
            logging.error(f"Error checking model availability: {str(e)}")
            return False
    
    def pull_model(self) -> bool:
        """Pull the model if not available"""
        try:
            response = requests.post(
                f"{self.base_url}/api/pull",
                json={"name": self.model},
                timeout=300  # 5 minutes timeout for model pulling
            )
            return response.status_code == 200
        except Exception as e:
            logging.error(f"Error pulling model: {str(e)}")
            return False
