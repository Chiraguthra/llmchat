class ChatWidget {
    constructor() {
        this.isOpen = false;
        this.sessionId = null;
        this.widget = null;
        this.toggle = null;
        this.messageInput = null;
        this.sendButton = null;
        this.messagesContainer = null;
        
        this.createWidget();
        this.initializeEventListeners();
    }
    
    createWidget() {
        // Create toggle button
        this.toggle = document.createElement('button');
        this.toggle.className = 'chat-widget-toggle';
        this.toggle.innerHTML = '💬';
        this.toggle.title = 'Open Chat';
        document.body.appendChild(this.toggle);
        
        // Create widget container
        this.widget = document.createElement('div');
        this.widget.className = 'chat-widget';
        this.widget.style.display = 'none';
        
        this.widget.innerHTML = `
            <div class="chat-widget-header">
                <div>
                    <strong>Chat Assistant</strong>
                    <br>
                    <small>Ask about your documents</small>
                </div>
                <button class="btn btn-sm btn-outline-light" id="closeWidget">✕</button>
            </div>
            <div class="chat-widget-body" id="widgetMessages">
                <div class="text-center text-muted py-3">
                    <div style="font-size: 2rem;">💬</div>
                    <p class="mt-2 mb-0">Hello! How can I help you today?</p>
                </div>
            </div>
            <div class="chat-widget-footer">
                <div class="input-group input-group-sm">
                    <input type="text" class="form-control" id="widgetMessageInput" 
                           placeholder="Type your message..." maxlength="500">
                    <button class="btn btn-primary" type="button" id="widgetSendButton">
                        Send
                    </button>
                </div>
            </div>
        `;
        
        document.body.appendChild(this.widget);
        
        // Get references to elements
        this.messageInput = document.getElementById('widgetMessageInput');
        this.sendButton = document.getElementById('widgetSendButton');
        this.messagesContainer = document.getElementById('widgetMessages');
        this.closeButton = document.getElementById('closeWidget');
    }
    
    initializeEventListeners() {
        // Toggle widget
        this.toggle.addEventListener('click', () => this.toggleWidget());
        this.closeButton.addEventListener('click', () => this.closeWidget());
        
        // Send message
        this.sendButton.addEventListener('click', () => this.sendMessage());
        this.messageInput.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') {
                this.sendMessage();
            }
        });
        
        // Input validation
        this.messageInput.addEventListener('input', () => {
            this.sendButton.disabled = !this.messageInput.value.trim();
        });
    }
    
    toggleWidget() {
        if (this.isOpen) {
            this.closeWidget();
        } else {
            this.openWidget();
        }
    }
    
    openWidget() {
        this.widget.style.display = 'flex';
        this.toggle.style.display = 'none';
        this.isOpen = true;
        this.messageInput.focus();
    }
    
    closeWidget() {
        this.widget.style.display = 'none';
        this.toggle.style.display = 'flex';
        this.isOpen = false;
    }
    
    clearWelcomeMessage() {
        if (this.messagesContainer.querySelector('.text-center')) {
            this.messagesContainer.innerHTML = '';
        }
    }
    
    async sendMessage() {
        const message = this.messageInput.value.trim();
        if (!message) return;
        
        this.clearWelcomeMessage();
        
        // Disable input while processing
        this.setInputState(false);
        
        // Add user message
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
        messageDiv.className = `widget-message ${type}`;
        
        const contentDiv = document.createElement('div');
        contentDiv.textContent = content;
        messageDiv.appendChild(contentDiv);
        
        // Add context indicator for assistant messages
        if (type === 'assistant' && contextUsed) {
            const contextBadge = document.createElement('div');
            contextBadge.className = 'badge bg-info mt-1';
            contextBadge.style.fontSize = '0.65rem';
            contextBadge.textContent = 'Used document context';
            messageDiv.appendChild(contextBadge);
        }
        
        this.messagesContainer.appendChild(messageDiv);
        this.scrollToBottom();
    }
    
    addLoadingMessage() {
        const loadingId = 'widget-loading-' + Date.now();
        const messageDiv = document.createElement('div');
        messageDiv.className = 'widget-message assistant';
        messageDiv.id = loadingId;
        
        const loadingContent = document.createElement('div');
        loadingContent.innerHTML = `
            <span class="typing-indicator"></span>
            <span class="typing-indicator"></span>
            <span class="typing-indicator"></span>
            <span class="ms-2">Thinking...</span>
        `;
        
        messageDiv.appendChild(loadingContent);
        this.messagesContainer.appendChild(messageDiv);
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
        this.messagesContainer.scrollTop = this.messagesContainer.scrollHeight;
    }
}

// Initialize chat widget when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    new ChatWidget();
});
