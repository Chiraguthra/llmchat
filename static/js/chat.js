class ChatManager {
    constructor() {
        this.sessionId = null;
        this.messageInput = document.getElementById('messageInput');
        this.sendButton = document.getElementById('sendButton');
        this.chatMessages = document.getElementById('chatMessages');
        
        this.initializeEventListeners();
        this.clearWelcomeMessage();
    }
    
    initializeEventListeners() {
        this.sendButton.addEventListener('click', () => this.sendMessage());
        this.messageInput.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') {
                this.sendMessage();
            }
        });
        
        this.messageInput.addEventListener('input', () => {
            this.sendButton.disabled = !this.messageInput.value.trim();
        });
    }
    
    clearWelcomeMessage() {
        // Clear the welcome message when first interaction occurs
        this.messageInput.addEventListener('focus', () => {
            if (this.chatMessages.querySelector('.text-center')) {
                this.chatMessages.innerHTML = '';
            }
        }, { once: true });
    }
    
    async sendMessage() {
        const message = this.messageInput.value.trim();
        if (!message) return;
        
        // Disable input while processing
        this.setInputState(false);
        
        // Add user message to chat
        this.addMessage('user', message);
        this.messageInput.value = '';
        
        // Add loading message
        const loadingId = this.addLoadingMessage();
        
        try {
            const response = await fetch('/api/chat', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    message: message,
                    session_id: this.sessionId
                })
            });
            
            const data = await response.json();
            
            // Remove loading message
            this.removeLoadingMessage(loadingId);
            
            if (response.ok) {
                this.sessionId = data.session_id;
                this.addMessage('assistant', data.response, data.context_used);
            } else {
                this.addMessage('assistant', `Error: ${data.error || 'Unknown error occurred'}`);
            }
        } catch (error) {
            console.error('Error sending message:', error);
            this.removeLoadingMessage(loadingId);
            this.addMessage('assistant', 'Sorry, I encountered an error. Please try again.');
        }
        
        // Re-enable input
        this.setInputState(true);
    }
    
    addMessage(type, content, contextUsed = false) {
        const messageDiv = document.createElement('div');
        messageDiv.className = `chat-message ${type}`;
        
        const contentDiv = document.createElement('div');
        contentDiv.textContent = content;
        messageDiv.appendChild(contentDiv);
        
        // Add context indicator for assistant messages
        if (type === 'assistant' && contextUsed) {
            const contextBadge = document.createElement('span');
            contextBadge.className = 'badge bg-info context-badge';
            contextBadge.textContent = 'Context used';
            messageDiv.appendChild(contextBadge);
        }
        
        this.chatMessages.appendChild(messageDiv);
        this.scrollToBottom();
    }
    
    addLoadingMessage() {
        const loadingId = 'loading-' + Date.now();
        const messageDiv = document.createElement('div');
        messageDiv.className = 'chat-message loading';
        messageDiv.id = loadingId;
        
        const loadingContent = document.createElement('div');
        loadingContent.innerHTML = `
            <span class="typing-indicator"></span>
            <span class="typing-indicator"></span>
            <span class="typing-indicator"></span>
            <span class="ms-2">Thinking...</span>
        `;
        
        messageDiv.appendChild(loadingContent);
        this.chatMessages.appendChild(messageDiv);
        this.scrollToBottom();
        
        return loadingId;
    }
    
    removeLoadingMessage(loadingId) {
        const loadingElement = document.getElementById(loadingId);
        if (loadingElement) {
            loadingElement.remove();
        }
    }
    
    setInputState(enabled) {
        this.messageInput.disabled = !enabled;
        this.sendButton.disabled = !enabled;
        
        if (enabled) {
            this.messageInput.focus();
        }
    }
    
    scrollToBottom() {
        this.chatMessages.scrollTop = this.chatMessages.scrollHeight;
    }
}

// Initialize chat manager when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    feather.replace();
    new ChatManager();
});
