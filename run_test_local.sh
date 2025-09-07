#!/bin/bash

# Script to run the MedGemma 4B local model test

echo "Activating virtual environment..."
source medgemma4b-env/bin/activate

echo "Running MedGemma 4B local model test..."
python test_medgemma_local.py

echo "Test completed!"