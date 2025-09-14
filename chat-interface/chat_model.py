#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
MedGemma chat model integration
Handles loading the model and generating responses
"""

import os
import torch
import logging
from transformers import AutoProcessor, AutoModelForImageTextToText

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MedGemmaChatModel:
    def __init__(self):
        """Initialize the MedGemma model and processor"""
        self.model = None
        self.processor = None
        # Correct path to the model directory
        # self.model_path = "../../medgemma-4b-it"
        self.model_path = "/mnt/ramdisk/medgemma-4b-it"
        self.load_model()
    
    def load_model(self):
        """Load the MedGemma model from local files"""
        try:
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(f"Model directory {self.model_path} not found!")
            
            logger.info("Loading MedGemma model and processor from local files...")
            
            # Load model and processor from local files
            self.model = AutoModelForImageTextToText.from_pretrained(
                self.model_path,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                offload_buffers=True,
            )
            self.processor = AutoProcessor.from_pretrained(self.model_path, use_fast=False)
            
            logger.info("Model loaded successfully!")
            
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise
    
    def format_messages(self, user_message, history):
        """Format messages for the model"""
        # Start with system message - instructing less concise responses
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": "You are a helpful medical assistant. Provide detailed and comprehensive answers. Respond in the same language as the user's question. Be conversational and thorough."}]
            }
        ]
        
        # Add conversation history
        for item in history:
            messages.append({
                "role": "user",
                "content": [{"type": "text", "text": item["user"]}]
            })
            messages.append({
                "role": "assistant",
                "content": [{"type": "text", "text": item["assistant"]}]
            })
        
        # Add current user message
        messages.append({
            "role": "user",
                "content": [{"type": "text", "text": user_message}]
        })
        
        return messages
    
    def generate_response(self, user_message, history=None):
        """Generate a response from the model"""
        if self.model is None or self.processor is None:
            raise RuntimeError("Model not loaded!")
        
        if history is None:
            history = []
        
        try:
            # Format messages for the model
            messages = self.format_messages(user_message, history)
            
            # Process the input
            inputs = self.processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt"
            ).to(self.model.device, dtype=torch.bfloat16)
            
            input_len = inputs["input_ids"].shape[-1]
            
            # Generate response with more detailed parameters
            with torch.inference_mode():
                generation = self.model.generate(
                    **inputs, 
                    max_new_tokens=300,  # Increased from 50 to 300 for more detailed responses
                    do_sample=True,  # Changed to True for more varied responses
                    temperature=0.7,
                    top_p=0.9,
                    repetition_penalty=1.1
                )
                generation = generation[0][input_len:]
            
            # Decode the response
            decoded = self.processor.decode(generation, skip_special_tokens=True)
            return decoded
            
        except Exception as e:
            logger.error(f"Error generating response: {str(e)}")
            raise