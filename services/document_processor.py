import os
import logging
import traceback
import PyPDF2
import docx
from typing import List, Tuple
from app import db
from models import Document, DocumentChunk
from config import Config
from services.vector_store import VectorStore

class DocumentProcessor:
    def __init__(self):
        self.chunk_size = Config.CHUNK_SIZE
        self.chunk_overlap = Config.CHUNK_OVERLAP
        self.vector_store = VectorStore()
        print(f"DocumentProcessor initialized with chunk size {self.chunk_size} and overlap {self.chunk_overlap}")
    
    def process_document(self, document: Document) -> bool:
        """Process a document: extract text, chunk it, and store in vector database"""
        try:
            # Extract text from document
            text = self._extract_text(document.file_path, document.mime_type)
            if not text:
                logging.error(f"No text extracted from document {document.filename}")
                return False
            
            # Chunk the text
            chunks = self._chunk_text(text)
            if not chunks:
                logging.error(f"No chunks created from document {document.filename}")
                return False
            
            # Store chunks in database and vector store
            success = self._store_chunks(document, chunks)
            
            # Update document status
            document.processed = success
            document.chunk_count = len(chunks) if success else 0
            db.session.commit()
            
            return success
            
        except Exception as e:
            logging.error(f"Error processing document {document.filename}: {str(e)}")
            logging.error(f"Traceback: {traceback.format_exc()}")
            return False
    
    def _extract_text(self, file_path: str, mime_type: str) -> str:
        """Extract text from various file types"""
        try:
            if mime_type == 'application/pdf' or file_path.lower().endswith('.pdf'):
                return self._extract_pdf_text(file_path)
            elif mime_type == 'application/vnd.openxmlformats-officedocument.wordprocessingml.document' or file_path.lower().endswith('.docx'):
                return self._extract_docx_text(file_path)
            elif mime_type == 'text/plain' or file_path.lower().endswith('.txt'):
                return self._extract_txt_text(file_path)
            else:
                logging.warning(f"Unsupported file type: {mime_type}")
                return ""
        except Exception as e:
            logging.error(f"Error extracting text from {file_path}: {str(e)}")
            return ""
    
    def _extract_pdf_text(self, file_path: str) -> str:
        """Extract text from PDF file"""
        text = ""
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
        except Exception as e:
            logging.error(f"Error reading PDF {file_path}: {str(e)}")
        return text.strip()
    
    def _extract_docx_text(self, file_path: str) -> str:
        """Extract text from DOCX file"""
        try:
            doc = docx.Document(file_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text.strip()
        except Exception as e:
            logging.error(f"Error reading DOCX {file_path}: {str(e)}")
            return ""
    
    def _extract_txt_text(self, file_path: str) -> str:
        """Extract text from TXT file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read().strip()
        except Exception as e:
            logging.error(f"Error reading TXT {file_path}: {str(e)}")
            return ""
    
    def _chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping chunks"""
        if not text:
            return []
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            # If this is not the last chunk, try to break at a sentence or word boundary
            if end < len(text):
                # Look for sentence boundary
                sentence_end = text.rfind('.', start, end)
                if sentence_end > start:
                    end = sentence_end + 1
                else:
                    # Look for word boundary
                    word_end = text.rfind(' ', start, end)
                    if word_end > start:
                        end = word_end
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # Move start position with overlap
            start = end - self.chunk_overlap
            if start >= len(text):
                break
        
        return chunks
    
    def _store_chunks(self, document: Document, chunks: List[str]) -> bool:
        """Store chunks in database and vector store"""
        try:
            # Generate embeddings and store in vector database
            vector_ids = self.vector_store.add_documents(chunks, document.id)
            
            if not vector_ids or len(vector_ids) != len(chunks):
                logging.error(f"Failed to store all chunks in vector database for document {document.filename}")
                return False
            
            # Store chunks in SQL database
            for i, (chunk, vector_id) in enumerate(zip(chunks, vector_ids)):
                chunk_obj = DocumentChunk(
                    document_id=document.id,
                    chunk_index=i,
                    content=chunk,
                    vector_id=vector_id
                )
                db.session.add(chunk_obj)
            
            db.session.commit()
            return True
            
        except Exception as e:
            logging.error(f"Error storing chunks for document {document.filename}: {str(e)}")
            db.session.rollback()
            return False
