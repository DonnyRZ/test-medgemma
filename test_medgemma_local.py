#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Test script for MedGemma 4B with local model files
"""

import torch
import time
from transformers import AutoProcessor, AutoModelForImageTextToText
import os

def test_with_local_model():
    """Test MedGemma using the local model files"""
    print("Testing MedGemma 4B with local model files...")
    
    # Path to the local model directory
    model_path = "../medgemma-4b-it"
    
    # Check if the model directory exists
    if not os.path.exists(model_path):
        print(f"Model directory {model_path} not found!")
        return
    
    try:
        # Load model and processor from local files
        print("Loading model and processor from local files...")
        model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        processor = AutoProcessor.from_pretrained(model_path)
        
        print("Model loaded successfully!")
        
        # Example medical diagnosis text
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": "You are an expert medical doctor."}]
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "A 45-year-old male presents with chest pain, shortness of breath, and fatigue for the past 3 days. He has a history of hypertension and smokes half a pack of cigarettes daily. What are the possible diagnoses and recommendations?"}
                ]
            }
        ]
        
        print("Input diagnosis text:")
        print(messages[1]["content"][0]["text"])
        print("\nProcessing input...")
        
        # Process the input
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt"
        ).to(model.device, dtype=torch.bfloat16)
        
        input_len = inputs["input_ids"].shape[-1]
        
        print("Generating response...")
        
        # Time the generation process
        start_time = time.time()
        with torch.inference_mode():
            generation = model.generate(**inputs, max_new_tokens=300, do_sample=False)
            generation = generation[0][input_len:]
        end_time = time.time()
        
        generation_time = end_time - start_time
        
        decoded = processor.decode(generation, skip_special_tokens=True)
        print(f"\nModel response (generated in {generation_time:.2f} seconds):")
        print(decoded)
        
    except Exception as e:
        print(f"An error occurred: {str(e)}")
        print("Make sure you have:")
        print("1. All required dependencies installed")
        print("2. Sufficient GPU memory (at least 8GB recommended)")
        print("3. The model files in the correct directory")

def test_simple_medical_qa():
    """Test with a simpler medical question"""
    print("\n" + "="*50)
    print("Testing MedGemma 4B with simple medical QA...")
    
    model_path = "../medgemma-4b-it"
    
    try:
        # Load model and processor
        model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        processor = AutoProcessor.from_pretrained(model_path)
        
        # Simple medical question
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": "You are a helpful medical assistant."}]
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What are the symptoms of diabetes?"}
                ]
            }
        ]
        
        print("Input question:")
        print(messages[1]["content"][0]["text"])
        print("\nProcessing input...")
        
        # Process the input
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt"
        ).to(model.device, dtype=torch.bfloat16)
        
        input_len = inputs["input_ids"].shape[-1]
        
        print("Generating response...")
        
        # Time the generation process
        start_time = time.time()
        with torch.inference_mode():
            generation = model.generate(**inputs, max_new_tokens=200, do_sample=False)
            generation = generation[0][input_len:]
        end_time = time.time()
        
        generation_time = end_time - start_time
        
        decoded = processor.decode(generation, skip_special_tokens=True)
        print(f"\nModel response (generated in {generation_time:.2f} seconds):")
        print(decoded)
        
    except Exception as e:
        print(f"An error occurred: {str(e)}")

def test_custom_medical_question():
    """Test with a custom medical question"""
    print("\n" + "="*50)
    print("Testing MedGemma 4B with custom medical question...")
    
    model_path = "../medgemma-4b-it"
    
    try:
        # Load model and processor
        model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        processor = AutoProcessor.from_pretrained(model_path)
        
        # Custom medical question
        question = input("Enter your medical question: ")
        
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": "You are a helpful medical assistant."}]
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": question}
                ]
            }
        ]
        
        print(f"\nInput question:\n{question}")
        print("\nProcessing input...")
        
        # Process the input
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt"
        ).to(model.device, dtype=torch.bfloat16)
        
        input_len = inputs["input_ids"].shape[-1]
        
        print("Generating response...")
        
        # Time the generation process
        start_time = time.time()
        with torch.inference_mode():
            generation = model.generate(**inputs, max_new_tokens=300, do_sample=False)
            generation = generation[0][input_len:]
        end_time = time.time()
        
        generation_time = end_time - start_time
        
        decoded = processor.decode(generation, skip_special_tokens=True)
        print(f"\nModel response (generated in {generation_time:.2f} seconds):")
        print(decoded)
        
    except Exception as e:
        print(f"An error occurred: {str(e)}")

if __name__ == "__main__":
    print("MedGemma 4B Local Model Test")
    print("="*50)
    
    # Check if CUDA is available
    if torch.cuda.is_available():
        print(f"CUDA is available. Using GPU: {torch.cuda.get_device_name()}")
    else:
        print("CUDA is not available. Using CPU (will be slower)")
    
    try:
        # Run tests
        test_with_local_model()
        test_simple_medical_qa()
        
        # Uncomment the following line if you want to test with a custom question
        # test_custom_medical_question()
        
        print("\n" + "="*50)
        print("All tests completed successfully!")
        
    except Exception as e:
        print(f"An error occurred: {str(e)}")