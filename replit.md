# RAG Chatbot System

## Overview

This is a Flask-based RAG (Retrieval-Augmented Generation) chatbot system that allows users to upload documents and chat with them using AI. The system processes documents, stores them in a vector database, and uses semantic search to provide context-aware responses through a local LLM.

## System Architecture

### Backend Architecture
- **Framework**: Flask with SQLAlchemy for database management
- **Database**: SQLite by default, configurable via environment variables
- **Vector Database**: Milvus for storing and searching document embeddings
- **LLM**: Ollama for local language model inference
- **Embedding Model**: Sentence Transformers (all-MiniLM-L6-v2)

### Frontend Architecture
- **Templates**: Jinja2 templates with Bootstrap 5 dark theme
- **JavaScript**: Vanilla JS for chat functionality and widget implementation
- **Styling**: Custom CSS with Bootstrap integration
- **Widget**: Embeddable chat widget for external websites

## Key Components

### Document Processing Pipeline
1. **File Upload**: Handles PDF, DOCX, and TXT files up to 16MB
2. **Text Extraction**: Extracts text content from uploaded documents
3. **Chunking**: Splits documents into manageable chunks (1000 chars with 200 overlap)
4. **Embedding**: Converts text chunks to vector embeddings
5. **Storage**: Stores embeddings in Milvus vector database

### RAG Service
- **Context Retrieval**: Searches vector database for relevant document chunks
- **Response Generation**: Combines retrieved context with user query for LLM
- **Context Management**: Limits context length to 4000 characters
- **Fallback Handling**: Provides error responses when services fail

### Chat System
- **Session Management**: Tracks chat sessions and message history
- **Real-time Chat**: Interactive chat interface with typing indicators
- **Context Awareness**: Uses retrieved document context for responses
- **Message Persistence**: Stores chat history in SQLite database

### Widget System
- **Embeddable Widget**: Standalone chat widget for external websites
- **Responsive Design**: Works on desktop and mobile devices
- **Easy Integration**: Simple JavaScript inclusion for websites

## Data Flow

1. **Document Upload**: User uploads document → Flask processes and stores file
2. **Document Processing**: Background service extracts text → chunks content → generates embeddings → stores in Milvus
3. **Chat Query**: User asks question → system searches Milvus for relevant chunks → retrieves context → sends to Ollama LLM → returns response
4. **Response Display**: Generated response displayed in chat interface with source context

## External Dependencies

### Required Services
- **Milvus**: Vector database for similarity search
  - Default: localhost:19530
  - Configurable via `MILVUS_HOST` and `MILVUS_PORT`
- **Ollama**: Local LLM inference server
  - Default: localhost:11434 with llama2 model
  - Configurable via `OLLAMA_HOST`, `OLLAMA_PORT`, and `OLLAMA_MODEL`

### Python Libraries
- Flask and Flask-SQLAlchemy for web framework
- PyPDF2 and python-docx for document processing
- sentence-transformers for text embeddings
- pymilvus for vector database operations
- requests for HTTP communication with Ollama

## Deployment Strategy

### Local Development
- Run with `python main.py` on port 5000
- Uses SQLite database by default
- Requires Milvus and Ollama services running locally

### Production Considerations
- Configure `DATABASE_URL` for PostgreSQL or other production databases
- Set `SESSION_SECRET` environment variable
- Deploy Milvus and Ollama on separate services
- Use reverse proxy (nginx) for static file serving
- Consider rate limiting for API endpoints

### Environment Variables
```
DATABASE_URL=postgresql://user:pass@host:port/db
SESSION_SECRET=your-secret-key
MILVUS_HOST=milvus-host
MILVUS_PORT=19530
OLLAMA_HOST=ollama-host
OLLAMA_PORT=11434
OLLAMA_MODEL=llama2
```

## Changelog

Changelog:
- July 04, 2025. Initial setup

## User Preferences

Preferred communication style: Simple, everyday language.