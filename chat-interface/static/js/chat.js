// chat.js - Client-side functionality for MedGemma chat interface

document.addEventListener('DOMContentLoaded', function() {
    // Get DOM elements
    const chatHistory = document.getElementById('chatHistory');
    const userInput = document.getElementById('userInput');
    const sendButton = document.getElementById('sendButton');
    const loadingIndicator = document.getElementById('loadingIndicator');
    
    // Store conversation history
    let conversationHistory = [];
    
    // Function to add a message to the chat
    function addMessage(role, content, generationTime = null) {
        const messageDiv = document.createElement('div');
        messageDiv.className = `message ${role}-message`;
        
        const contentDiv = document.createElement('div');
        contentDiv.className = 'message-content';
        contentDiv.textContent = content;
        
        messageDiv.appendChild(contentDiv);
        
        // Add generation time if provided
        if (generationTime !== null) {
            const timeDiv = document.createElement('div');
            timeDiv.className = 'message-time';
            timeDiv.textContent = `Generated in ${generationTime.toFixed(2)} seconds`;
            messageDiv.appendChild(timeDiv);
        }
        
        chatHistory.appendChild(messageDiv);
        
        // Scroll to bottom
        chatHistory.scrollTop = chatHistory.scrollHeight;
    }
    
    // Function to send a message to the backend
    async function sendMessage() {
        const message = userInput.value.trim();
        if (!message) return;
        
        // Add user message to chat
        addMessage('user', message);
        
        // Clear input and disable send button
        userInput.value = '';
        sendButton.disabled = true;
        loadingIndicator.style.display = 'flex';
        
        try {
            // Send message to backend
            const response = await fetch('/chat', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    message: message,
                    history: conversationHistory
                })
            });
            
            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }
            
            const data = await response.json();
            
            // Add assistant message to chat
            addMessage('assistant', data.response, data.generation_time);
            
            // Add to conversation history
            conversationHistory.push({
                user: message,
                assistant: data.response
            });
            
            // Limit history to last 5 exchanges to manage context
            if (conversationHistory.length > 5) {
                conversationHistory.shift();
            }
            
        } catch (error) {
            console.error('Error sending message:', error);
            addMessage('system', 'Sorry, there was an error processing your request. Please try again.');
        } finally {
            // Re-enable send button and hide loading indicator
            sendButton.disabled = false;
            loadingIndicator.style.display = 'none';
            userInput.focus();
        }
    }
    
    // Event listeners
    sendButton.addEventListener('click', sendMessage);
    
    userInput.addEventListener('keypress', function(e) {
        if (e.key === 'Enter') {
            sendMessage();
        }
    });
    
    // Focus the input field on load
    userInput.focus();
});