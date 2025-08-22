from app import db
from datetime import datetime
from sqlalchemy.sql import func

class Document(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(255), nullable=False)
    original_filename = db.Column(db.String(255), nullable=False)
    file_path = db.Column(db.String(500), nullable=False)
    file_size = db.Column(db.Integer, nullable=False)
    mime_type = db.Column(db.String(100), nullable=False)
    upload_date = db.Column(db.DateTime, default=datetime.utcnow)
    processed = db.Column(db.Boolean, default=False)
    processed_date = db.Column(db.DateTime, nullable=True)
    chunk_count = db.Column(db.Integer, default=0)
    
    def __repr__(self):
        return f'<Document {self.filename}>'

class DocumentChunk(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    document_id = db.Column(db.Integer, db.ForeignKey('document.id', ondelete='CASCADE'), nullable=False)
    chunk_index = db.Column(db.Integer, nullable=False)
    content = db.Column(db.Text, nullable=False)
    vector_id = db.Column(db.String(100), nullable=True)  # Milvus vector ID
    created_date = db.Column(db.DateTime, default=datetime.utcnow)
    
    document = db.relationship('Document', backref=db.backref('chunks', lazy=True, cascade='all, delete-orphan'))
    
    def __repr__(self):
        return f'<DocumentChunk {self.document_id}-{self.chunk_index}>'

class ChatSession(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(db.String(100), unique=True, nullable=False)
    created_date = db.Column(db.DateTime, default=datetime.utcnow)
    last_activity = db.Column(db.DateTime, default=datetime.utcnow)
    
    def __repr__(self):
        return f'<ChatSession {self.session_id}>'

class ChatMessage(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(db.Integer, db.ForeignKey('chat_session.id'), nullable=False)
    message_type = db.Column(db.String(20), nullable=False)  # 'user' or 'assistant'
    content = db.Column(db.Text, nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    context_used = db.Column(db.Text, nullable=True)  # Retrieved context for RAG
    
    session = db.relationship('ChatSession', backref=db.backref('messages', lazy=True))
    
    def __repr__(self):
        return f'<ChatMessage {self.message_type}: {self.content[:50]}...>'
