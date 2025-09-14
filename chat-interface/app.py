#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Flask web application for MedGemma 4B chat interface
"""

import os
import sys
import json
import time
import logging
from flask import Flask, render_template, request, jsonify

# Add parent directory to path to import chat_model
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from chat_model import MedGemmaChatModel

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)

# Initialize the model (load once at startup)
model = MedGemmaChatModel()

@app.route('/')
def index():
    """Serve the main chat interface page"""
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    """Handle chat messages and return model responses"""
    try:
        # Get the user message from the request
        data = request.get_json()
        user_message = data.get('message', '')
        
        if not user_message:
            return jsonify({'error': 'No message provided'}), 400
        
        # Get conversation history if provided
        history = data.get('history', [])
        
        # Process the message with the model
        start_time = time.time()
        response = model.generate_response(user_message, history)
        end_time = time.time()
        
        generation_time = end_time - start_time
        
        # Return the response
        return jsonify({
            'response': response,
            'generation_time': generation_time
        })
        
    except Exception as e:
        logger.error(f"Error processing chat request: {str(e)}")
        return jsonify({'error': 'An error occurred processing your request'}), 500

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({'status': 'healthy'})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080, debug=True)