# MedGemma 4B Chat Interface

A web-based chat interface for interacting with the locally installed MedGemma 4B medical model.

## Features

- Real-time chat interface with MedGemma 4B
- Conversation history context preservation
- Response timing metrics
- Professional medical-themed UI
- Responsive design for desktop and mobile

## Prerequisites

1. MedGemma 4B model files in the correct directory (`../../medgemma-4b-it/` relative to this directory)
2. Python 3.8 or higher
3. CUDA-compatible GPU (recommended for faster inference)

## Setup and Installation

1. **Navigate to the chat interface directory:**
   ```bash
   cd /home/data/workspace/KBI/testing-speech2text/test-medgemma4b/chat-interface
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Running the Application

1. **Start the chat interface server:**
   ```bash
   python app.py
   ```

2. **View the startup messages:**
   You should see output similar to:
   ```
   INFO:chat_model:Loading MedGemma model and processor from local files...
   INFO:chat_model:Model loaded successfully!
   WARNING: This is a development server. Do not use it in a production deployment.
   Use a production WSGI server instead.
   * Running on all addresses (0.0.0.0)
   * Running on http://127.0.0.1:8080
   * Running on http://[your-ip]:8080
   ```

3. **Access the interface:**
   Open your browser and navigate to `http://localhost:8080`

## Usage

1. Type your medical question in the input field at the bottom
2. Press Enter or click Send to submit your question
3. View the model's response in the chat history
4. Continue the conversation with follow-up questions

## API Endpoints

- `GET /` - Serve the chat interface
- `POST /chat` - Process chat messages
- `GET /health` - Health check endpoint

## Project Structure

```
chat-interface/
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── chat_model.py          # Model integration logic
├── README.md              # This documentation
├── templates/
│   └── index.html         # Main chat interface page
└── static/
    ├── css/
    │   └── style.css      # Styling for the chat interface
    └── js/
        └── chat.js        # Client-side JavaScript for interactivity
```

## Customization

You can modify the following aspects:

- **Styling**: Edit `static/css/style.css` to change the appearance
- **JavaScript behavior**: Edit `static/js/chat.js` to modify client-side functionality
- **Model parameters**: Edit `chat_model.py` to adjust generation parameters
- **Server configuration**: Edit `app.py` to modify Flask settings (including port)

## Stopping the Application

To stop the application, press `Ctrl+C` in the terminal where it's running.

## Troubleshooting

### Common Issues

1. **Model loading errors:**
   - Ensure the MedGemma model files are in the correct directory (`../../medgemma-4b-it/`)
   - Check that all required dependencies are installed

2. **CUDA out of memory:**
   - Reduce `max_new_tokens` in `chat_model.py`
   - Ensure no other GPU-intensive processes are running

3. **Port already in use:**
   - Change the port in `app.py` (default is 8080)
   - Or stop any other applications using port 8080

4. **Slow responses:**
   - Using CPU instead of GPU will be significantly slower
   - Large conversation history may slow down processing

## Security

This interface is intended for local use only. Do not expose it to public networks without proper security measures.