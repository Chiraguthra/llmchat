from flask import render_template, request, jsonify, flash, redirect, url_for, session
from werkzeug.utils import secure_filename
import os
import uuid
import logging
from datetime import datetime

from app import app, db
from models import Document, ChatSession, ChatMessage
from services.document_processor import DocumentProcessor
from services.rag_service import RAGService

# Initialize services
document_processor = DocumentProcessor()
rag_service = RAGService()

ALLOWED_EXTENSIONS = {'pdf', 'docx', 'txt'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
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
                'file_size': doc.file_size
            })
        
        return jsonify({'documents': doc_list})
        
    except Exception as e:
        logging.error(f"Error getting documents: {str(e)}")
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
            from services.vector_store_simple import VectorStore
            vector_store = VectorStore()
            vector_store.delete_document_vectors(doc_id)
        except Exception as e:
            logging.warning(f"Error deleting vectors: {str(e)}")
        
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

@app.errorhandler(404)
def not_found(error):
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('500.html'), 500
