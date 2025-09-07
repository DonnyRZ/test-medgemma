# MedGemma 4B Testing Guide

This guide explains how to test the MedGemma 4B model using the local files you've downloaded.

## Prerequisites

1. The MedGemma 4B model files should be located in the parent directory (`../medgemma-4b-it/`)
2. Python 3.8 or higher
3. CUDA-compatible GPU (recommended for faster inference)

## Setup

1. **Activate the virtual environment:**
   ```bash
   source medgemma4b-env/bin/activate
   ```

2. **Verify dependencies are installed:**
   ```bash
   pip list | grep -E "(transformers|torch|accelerate|Pillow|requests|numpy|tqdm)"
   ```

## Running the Tests

### Option 1: Run the automated test script
```bash
python test_medgemma_local.py
```

This script will:
- Load the MedGemma 4B model from local files
- Run two medical scenarios:
  1. A complex diagnosis case with a 45-year-old male with chest pain
  2. A simple question about diabetes symptoms
- Display timing information for each generation

### Option 2: Run the test with timing script
```bash
./run_test_local.sh
```

This is a shell script that automates the process of activating the environment and running the test.

## Custom Testing

To test the model with your own medical questions:

1. Edit the `test_medgemma_local.py` file
2. Uncomment the line `# test_custom_medical_question()` in the main section
3. Run the script:
   ```bash
   python test_medgemma_local.py
   ```
4. When prompted, enter your medical question

## Expected Output

The test will show:
- Confirmation that the model is loading from local files
- GPU/CPU usage information
- Input prompts
- Model responses with generation time in seconds
- Any warnings or errors

## Troubleshooting

### Common Issues

1. **Insufficient GPU Memory:**
   - If you get CUDA out of memory errors, try reducing `max_new_tokens` in the generation parameters
   - Or ensure no other GPU-intensive processes are running

2. **Missing Dependencies:**
   - Run `pip install -r requirements.txt` to install all required packages

3. **Model Files Not Found:**
   - Ensure the `medgemma-4b-it` directory is in the parent folder
   - Check that all model files are present and not corrupted

### Model Information

- **Model Size:** 4B parameters
- **Model Type:** Multimodal (text + images)
- **Precision:** bfloat16
- **Recommended GPU Memory:** 8GB or higher

## Understanding the Output

The model will generate medical responses that:
- Are based on the training data up to July 2025
- Should not be used for actual medical diagnosis
- Are for research and educational purposes only
- May need verification by medical professionals

## Performance Metrics

The timing information shows:
- How long it takes to generate each response
- Performance can vary based on:
  - GPU capabilities
  - Length of the input prompt
  - Number of tokens being generated
  - System memory availability

## Security

This project now includes a `.gitignore` file to prevent accidental committing of:
- Virtual environment directories
- OS-generated files
- IDE configuration files
- Log files
- Environment variable files

## Cleanup

To deactivate the virtual environment when finished:
```bash
deactivate
```