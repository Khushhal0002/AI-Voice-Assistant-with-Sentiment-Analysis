# AI Voice Assistant with Sentiment Analysis

A Flask-based conversational assistant that accepts text or speech input, generates chatbot responses using Microsoft's DialoGPT-medium, and analyzes the sentiment of each user message with a multilingual BERT model. The web interface displays the conversation alongside sentiment labels and confidence scores.

## Project Overview

This project combines conversational AI, speech recognition, and natural language processing in a browser-based chat application. Users can type a message or use the microphone to dictate one. The backend processes the recognized text, predicts whether its sentiment is **Happy**, **Neutral**, or **Sad**, and generates a conversational response.

## Features

- **Text-based chat:** Send messages through the web interface.
- **Speech input:** Use browser speech recognition to convert spoken words into text (supported browsers required).
- **AI-generated responses:** Generate replies with `microsoft/DialoGPT-medium`.
- **Sentiment analysis:** Classify messages with `nlptown/bert-base-multilingual-uncased-sentiment`.
- **Confidence display:** Show the sentiment model's prediction score as a percentage.
- **Conversation history:** Keep the most recent interactions in server memory.
- **Responsive chat interface:** View messages and sentiment results in separate panels.

## Technology Stack

| Area | Tools / Libraries |
|---|---|
| Backend | Python, Flask |
| Conversational model | Hugging Face Transformers, Microsoft DialoGPT-medium |
| Sentiment analysis | Hugging Face Transformers, multilingual BERT sentiment model |
| Speech recognition | Browser Web Speech API; SpeechRecognition Python package in the optional audio-upload endpoint |
| Frontend | HTML, CSS, JavaScript |
| Deep learning | PyTorch |

## How It Works

1. The user enters a message or dictates it using the microphone.
2. The browser sends the recognized or typed text to the Flask `/chat` endpoint.
3. The sentiment pipeline predicts a star rating, which the application maps to Happy, Neutral, or Sad.
4. DialoGPT generates a response to the input.
5. The backend returns the response, sentiment label, confidence score, and timestamp as JSON.
6. The interface displays the chatbot reply and sentiment result.

### Sentiment mapping

| Model label | Application label |
|---|---|
| 4 or 5 stars | Happy |
| 3 stars | Neutral |
| 1 or 2 stars | Sad |

## Project Structure

```text
AI-Voice-Assistant/
├── app.py
├── Templates/
│   └── index.html
├── temp_audio/
└── README.md
```

`temp_audio/` is created by the Flask application when needed. It is used by the audio-upload endpoint.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repository>.git
cd <your-repository>
```

### 2. Create and activate a virtual environment

**Windows**

```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install Flask transformers torch SpeechRecognition
```

If you plan to use the backend `/voice_chat` audio-upload endpoint, install any additional audio support required by your operating system and the audio format you intend to upload. The current browser interface uses the browser's Web Speech API for microphone input and sends the resulting text to `/chat`.

### 4. Run the application

```bash
python app.py
```

Open the address below in your browser:

```text
http://127.0.0.1:5000/
```

The first run may take time because Transformers downloads the pretrained models from Hugging Face. An internet connection is required for the initial model download.

## Backend Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Serves the chat interface |
| `/chat` | POST | Accepts a JSON text message and returns the chatbot response and sentiment result |
| `/voice_chat` | POST | Accepts an uploaded audio file, transcribes it with SpeechRecognition/Google recognition, then processes the resulting text |
| `/chat_history` | GET | Returns the in-memory conversation history |

### Example request for `/chat`

```json
{
  "message": "I had a wonderful day."
}
```

The response includes `input_text`, `classification`, `score`, `response`, and `timestamp`.

## Notes and Limitations

- Microphone input in the supplied frontend depends on browser support for `webkitSpeechRecognition`; it may not work in every browser.
- The current frontend uses speech recognition to capture user input. It does **not** include text-to-speech playback of the assistant's response.
- The `/voice_chat` backend endpoint is implemented separately; the supplied frontend microphone flow currently sends its transcript to `/chat` rather than uploading audio to `/voice_chat`.
- The conversation history is stored in application memory, so it is cleared when the server restarts and is not shared across multiple application workers.
- DialoGPT is a pretrained conversational model and may produce generic, repetitive, or inaccurate responses. Sentiment predictions are model estimates, not definitive assessments of a person's emotions.
- GPU acceleration is used when CUDA is available; otherwise, the models run on CPU and may respond more slowly.

## Security Before Deployment

- Set a strong `FLASK_SECRET_KEY` environment variable. Do not rely on a hard-coded development fallback.
- Run behind a production-ready WSGI server rather than Flask's development server.
- Review upload validation, file handling, request limits, and error handling before exposing the application publicly.
- Do not commit credentials, private data, local IDE files, virtual environments, or temporary audio files to GitHub.

## Future Improvements

- Add text-to-speech so the assistant can speak its replies.
- Add persistent conversation storage using SQLite or another database.
- Improve context handling so the chatbot can maintain multi-turn conversations.
- Add stronger input validation and deployment configuration.
- Support additional browsers and more robust audio-upload workflows.

## License

Choose and add a license before making the repository open source. If no license is included, others do not automatically receive permission to reuse, modify, or distribute the code.
