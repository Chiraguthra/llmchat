from flask import render_template, request, jsonify, flash, redirect, url_for, session
from werkzeug.utils import secure_filename
import os
import uuid
import logging
from datetime import datetime

from app import app, db
from models import Document, DocumentChunk, ChatSession, ChatMessage
from services.document_processor import DocumentProcessor
from services.rag_service import RAGService
from services.crawler_rag import run_crawler_sync, process_document_url, process_document_urls

# Initialize services
document_processor = DocumentProcessor()
rag_service = RAGService()
print("RAGService initialized:", rag_service)

ALLOWED_EXTENSIONS = {'pdf', 'docx', 'txt'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    try:
        # Get documents from both SQLite and Milvus
        from services.vector_store import VectorStore
        vector_store = VectorStore()
        milvus_docs = vector_store.get_document_summary()
        
        # Get SQLite documents
        sqlite_docs = Document.query.order_by(Document.upload_date.desc()).all()
        
        # Combine documents
        all_docs = {}
        
        # Add SQLite documents
        for doc in sqlite_docs:
            all_docs[doc.id] = {
                'id': doc.id,
                'filename': doc.original_filename,
                'upload_date': doc.upload_date,
                'processed': doc.processed,
                'chunk_count': doc.chunk_count,
                'file_size': doc.file_size,
                'source': 'sqlite'
            }
        
        # Add Milvus documents (will overwrite SQLite entries with same ID)
        for doc in milvus_docs:
            collection_name = doc.get('collection_name', 'unknown')
            all_docs[doc['document_id']] = {
                'id': doc['document_id'],
                'filename': f"{collection_name} - Document {doc['document_id']}",  # Include collection name
                'upload_date': None,  # No upload date for Milvus docs
                'processed': True,  # Assume processed if in Milvus
                'chunk_count': doc['chunk_count'],
                'file_size': doc['total_content_length'],
                'source': 'milvus',
                'collection_name': collection_name,
                'preview': doc['preview']
            }
        
        # Convert to list and sort by ID (handle mixed string/int IDs)
        combined_docs = list(all_docs.values())
        combined_docs.sort(key=lambda x: str(x['id']))  # Convert to string for consistent sorting
        
        return render_template('index.html', documents=combined_docs)
        
    except Exception as e:
        logging.error(f"Error getting documents for index: {str(e)}")
        # Fallback to SQLite only
        documents = Document.query.order_by(Document.upload_date.desc()).all()
        return render_template('index.html', documents=documents)

@app.route('/upload')
def upload_page():
    return render_template('upload.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        flash('No file selected', 'error')
        return redirect(request.url)
    
    file = request.files['file']
    if file.filename == '':
        flash('No file selected', 'error')
        return redirect(request.url)
    
    if file and allowed_file(file.filename):
        try:
            # Generate unique filename
            filename = secure_filename(file.filename)
            unique_filename = f"{uuid.uuid4()}_{filename}"
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
            
            # Save file
            file.save(file_path)
            
            # Create document record
            document = Document(
                filename=unique_filename,
                original_filename=filename,
                file_path=file_path,
                file_size=os.path.getsize(file_path),
                mime_type=file.content_type or 'application/octet-stream'
            )
            
            db.session.add(document)
            db.session.commit()
            
            # Process document asynchronously (in real app, use Celery)
            try:
                success = document_processor.process_document(document)
                if success:
                    flash(f'Document "{filename}" uploaded and processed successfully!', 'success')
                else:
                    flash(f'Document "{filename}" uploaded but processing failed', 'warning')
            except Exception as e:
                logging.error(f"Error processing document: {str(e)}")
                flash(f'Document "{filename}" uploaded but processing failed: {str(e)}', 'error')
            
            return redirect(url_for('index'))
            
        except Exception as e:
            logging.error(f"Error uploading file: {str(e)}")
            flash(f'Error uploading file: {str(e)}', 'error')
            return redirect(request.url)
    else:
        flash('Invalid file type. Please upload PDF, DOCX, or TXT files.', 'error')
        return redirect(request.url)

@app.route('/chat')
def chat_page():
    return render_template('chat.html')

@app.route('/api/chat', methods=['POST'])
def chat():
    try:
        data = request.get_json()
        if not data or 'message' not in data:
            return jsonify({'error': 'Message is required'}), 400
        
        user_message = data['message'].strip()
        if not user_message:
            return jsonify({'error': 'Message cannot be empty'}), 400
        
        # Get or create session
        session_id = data.get('session_id')
        if not session_id:
            session_id = str(uuid.uuid4())
            chat_session = ChatSession(session_id=session_id)
            db.session.add(chat_session)
            db.session.commit()
        else:
            chat_session = ChatSession.query.filter_by(session_id=session_id).first()
            if not chat_session:
                chat_session = ChatSession(session_id=session_id)
                db.session.add(chat_session)
                db.session.commit()
        
        # Update last activity
        chat_session.last_activity = datetime.utcnow()
        db.session.commit()
        
        # Save user message
        user_msg = ChatMessage(
            session_id=chat_session.id,
            message_type='user',
            content=user_message
        )
        db.session.add(user_msg)
        db.session.commit()
        print('User message saved:', user_message)
        # Generate response using RAG
        response, context = rag_service.generate_response(user_message)
        
        # Save assistant response
        assistant_msg = ChatMessage(
            session_id=chat_session.id,
            message_type='assistant',
            content=response,
            context_used=context
        )
        db.session.add(assistant_msg)
        db.session.commit()
        
        return jsonify({
            'response': response,
            'session_id': session_id,
            'context_used': bool(context)
        })
        
    except Exception as e:
        logging.error(f"Error in chat endpoint: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/api/crawl', methods=['POST'])
def crawl_site():
    try:
        data = request.get_json(silent=True) or {}
        seeds = data.get('seeds')  # list or comma-separated string
        max_pages = data.get('max_pages')
        # Normalize seeds
        if isinstance(seeds, str):
            seeds = [s.strip() for s in seeds.split(',') if s.strip()]
        if seeds and not isinstance(seeds, list):
            return jsonify({'error': 'seeds must be a list of URLs or comma-separated string'}), 400
        # Run crawler synchronously for now (consider background task/executor for long runs)
        run_crawler_sync(seeds=seeds, max_pages=max_pages)
        return jsonify({'success': True, 'seeds': seeds or 'default', 'max_pages': max_pages or 'unlimited'})
    except Exception as e:
        logging.error(f"Error running crawler: {str(e)}")
        return jsonify({'error': 'Crawler failed', 'details': str(e)}), 500

@app.route('/api/chat/history/<session_id>')
def get_chat_history(session_id):
    try:
        chat_session = ChatSession.query.filter_by(session_id=session_id).first()
        if not chat_session:
            return jsonify({'messages': []})
        
        messages = ChatMessage.query.filter_by(session_id=chat_session.id)\
                                  .order_by(ChatMessage.timestamp.asc()).all()
        
        history = []
        for msg in messages:
            history.append({
                'type': msg.message_type,
                'content': msg.content,
                'timestamp': msg.timestamp.isoformat(),
                'context_used': bool(msg.context_used)
            })
        
        return jsonify({'messages': history})
        
    except Exception as e:
        logging.error(f"Error getting chat history: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/api/documents')
def get_documents():
    try:
        documents = Document.query.order_by(Document.upload_date.desc()).all()
        doc_list = []
        for doc in documents:
            doc_list.append({
                'id': doc.id,
                'filename': doc.original_filename,
                'upload_date': doc.upload_date.isoformat(),
                'processed': doc.processed,
                'chunk_count': doc.chunk_count,
                'file_size': doc.file_size,
                'source': 'sqlite'
            })
        
        return jsonify({'documents': doc_list})
        
    except Exception as e:
        logging.error(f"Error getting documents: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/api/vector-documents')
def get_vector_documents():
    """Get all documents from Milvus vector store"""
    try:
        from services.vector_store import VectorStore
        vector_store = VectorStore()
        documents = vector_store.get_document_summary()
        
        return jsonify({'documents': documents})
        
    except Exception as e:
        logging.error(f"Error getting vector documents: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/api/all-collections')
def get_all_collections():
    """Get all documents from all collections in Milvus"""
    try:
        from services.vector_store import VectorStore
        vector_store = VectorStore()
        documents = vector_store.get_all_collections_documents()
        
        return jsonify({'documents': documents})
        
    except Exception as e:
        logging.error(f"Error getting all collections: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/api/all-documents')
def get_all_documents():
    """Get documents from both SQLite and Milvus"""
    try:
        # Get documents from SQLite
        sqlite_docs = Document.query.order_by(Document.upload_date.desc()).all()
        sqlite_list = []
        for doc in sqlite_docs:
            sqlite_list.append({
                'id': doc.id,
                'filename': doc.original_filename,
                'upload_date': doc.upload_date.isoformat(),
                'processed': doc.processed,
                'chunk_count': doc.chunk_count,
                'file_size': doc.file_size,
                'source': 'sqlite'
            })
        
        # Get documents from Milvus
        try:
            from services.vector_store import VectorStore
            vector_store = VectorStore()
            milvus_docs = vector_store.get_document_summary()
            
            # Add source indicator
            for doc in milvus_docs:
                doc['source'] = 'milvus'
                doc['id'] = doc['document_id']  # Use document_id as id for consistency
        except Exception as e:
            logging.warning(f"Error getting Milvus documents: {str(e)}")
            milvus_docs = []
        
        # Combine and deduplicate based on document_id
        all_docs = {}
        
        # Add SQLite documents
        for doc in sqlite_list:
            all_docs[doc['id']] = doc
        
        # Add Milvus documents (will overwrite SQLite entries with same ID)
        for doc in milvus_docs:
            all_docs[doc['id']] = doc
        
        # Convert to list and sort by ID (handle mixed string/int IDs)
        combined_list = list(all_docs.values())
        combined_list.sort(key=lambda x: str(x['id']))  # Convert to string for consistent sorting
        
        return jsonify({
            'documents': combined_list,
            'sqlite_count': len(sqlite_list),
            'milvus_count': len(milvus_docs),
            'total_count': len(combined_list)
        })
        
    except Exception as e:
        logging.error(f"Error getting all documents: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/api/documents/<int:doc_id>', methods=['DELETE'])
def delete_document(doc_id):
    try:
        document = Document.query.get_or_404(doc_id)
        
        # Delete file from filesystem
        if os.path.exists(document.file_path):
            os.remove(document.file_path)
        
        # Delete from vector database
        try:
            from services.vector_store import VectorStore
            vector_store = VectorStore()
            vector_store.delete_document_vectors(doc_id)
        except Exception as e:
            logging.warning(f"Error deleting vectors: {str(e)}")
        
        # Delete related chunks first to satisfy NOT NULL FK constraint
        DocumentChunk.query.filter_by(document_id=doc_id).delete(synchronize_session=False)
        
        # Delete from database
        db.session.delete(document)
        db.session.commit()
        
        return jsonify({'success': True})
        
    except Exception as e:
        logging.error(f"Error deleting document: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/widget')
def widget():
    return render_template('widget.html')

@app.route('/document-processing')
def document_processing_page():
    return render_template('document_processing.html')

@app.errorhandler(404)
def not_found(error):
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('500.html'), 500


@app.route('/api/process-document-url', methods=['POST'])
def process_document_url_endpoint():
    """Process a single document URL and add to Milvus database"""
    try:
        data = request.get_json()
        if not data or 'url' not in data:
            return jsonify({'error': 'URL is required'}), 400
        
        url = data['url'].strip()
        tenant_id = data.get('tenant_id', 'default')
        
        if not url:
            return jsonify({'error': 'URL cannot be empty'}), 400
        
        # Process the document URL
        success = process_document_url(url, tenant_id)
        
        if success:
            return jsonify({
                'success': True,
                'message': f'Document from {url} processed successfully',
                'url': url,
                'tenant_id': tenant_id
            })
        else:
            return jsonify({
                'success': False,
                'error': f'Failed to process document from {url}',
                'url': url
            }), 400
            
    except Exception as e:
        logging.error(f"Error processing document URL: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500


@app.route('/api/process-document-urls', methods=['POST'])
def process_document_urls_endpoint():
    """Process multiple document URLs and add to Milvus database"""
    try:
        data = request.get_json()
        if not data or 'urls' not in data:
            return jsonify({'error': 'URLs list is required'}), 400
        
        urls = data['urls']
        tenant_id = data.get('tenant_id', 'default')
        
        if not isinstance(urls, list) or not urls:
            return jsonify({'error': 'URLs must be a non-empty list'}), 400
        
        # Process the document URLs
        results = process_document_urls(urls, tenant_id)
        
        # Count successes and failures
        success_count = sum(1 for success in results.values() if success)
        failure_count = len(results) - success_count
        
        return jsonify({
            'success': True,
            'message': f'Processed {len(results)} documents: {success_count} successful, {failure_count} failed',
            'results': results,
            'summary': {
                'total': len(results),
                'successful': success_count,
                'failed': failure_count
            }
        })
            
    except Exception as e:
        logging.error(f"Error processing document URLs: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500


@app.route('/api/crawl-with-documents', methods=['POST'])
def crawl_with_documents_endpoint():
    """Run crawler with document URLs included in seeds"""
    try:
        data = request.get_json()
        if not data or 'seeds' not in data:
            return jsonify({'error': 'Seeds list is required'}), 400
        
        seeds = data['seeds']
        max_pages = data.get('max_pages', 10)
        
        if not isinstance(seeds, list) or not seeds:
            return jsonify({'error': 'Seeds must be a non-empty list'}), 400
        
        # Run the crawler with document URLs
        run_crawler_sync(seeds=seeds, max_pages=max_pages)
        
        return jsonify({
            'success': True,
            'message': f'Crawler completed with {len(seeds)} seed URLs',
            'seeds': seeds,
            'max_pages': max_pages
        })
            
    except Exception as e:
        logging.error(f"Error running crawler with documents: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500
