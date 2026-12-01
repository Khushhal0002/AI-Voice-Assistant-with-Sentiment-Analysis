from flask import Flask, request, render_template, jsonify
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
import speech_recognition as sr
from functools import lru_cache
import logging
import os
from werkzeug.utils import secure_filename
import torch
from datetime import datetime
import json

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = os.environ.get('FLASK_SECRET_KEY', "c4d3d5e2b4414d7eaf57e5b1ffb3cdee")
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'temp_audio'

# Create upload folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)


# Initialize models with caching
@lru_cache(maxsize=1)
def get_sentiment_analyzer():
    return pipeline(
        "text-classification",
        model="nlptown/bert-base-multilingual-uncased-sentiment",
        device=0 if torch.cuda.is_available() else -1
    )


@lru_cache(maxsize=1)
def get_chatbot_models():
    model_name = "microsoft/DialoGPT-medium"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    if torch.cuda.is_available():
        model = model.to('cuda')
    return tokenizer, model


# Initialize models
sentiment_analyzer = get_sentiment_analyzer()
chatbot_tokenizer, chatbot_model = get_chatbot_models()


class ConversationHistory:
    def __init__(self, max_history=10):
        self.history = []
        self.max_history = max_history

    def add_interaction(self, user_input, bot_response, sentiment):
        self.history.append({
            'timestamp': datetime.now().isoformat(),
            'user_input': user_input,
            'bot_response': bot_response,
            'sentiment': sentiment
        })
        if len(self.history) > self.max_history:
            self.history.pop(0)

    def get_history(self):
        return self.history


conversation_history = ConversationHistory()


def generate_response(user_input):
    try:
        input_ids = chatbot_tokenizer.encode(
            user_input + chatbot_tokenizer.eos_token,
            return_tensors="pt"
        )
        if torch.cuda.is_available():
            input_ids = input_ids.to('cuda')

        response_ids = chatbot_model.generate(
            input_ids,
            max_length=100,
            pad_token_id=chatbot_tokenizer.eos_token_id,
            temperature=0.7,
            top_k=50,
            top_p=0.9,
            do_sample=True
        )
        response = chatbot_tokenizer.decode(
            response_ids[:, input_ids.shape[-1]:][0],
            skip_special_tokens=True
        )
        return response
    except Exception as e:
        logger.error(f"Error generating response: {str(e)}")
        return "I apologize, but I'm having trouble generating a response right now."


def analyze_sentiment(user_input):
    try:
        result = sentiment_analyzer(user_input)[0]
        sentiment_mapping = {
            '5 stars': "Happy",
            '4 stars': "Happy",
            '3 stars': "Neutral",
            '2 stars': "Sad",
            '1 star': "Sad"
        }
        sentiment = sentiment_mapping.get(result['label'], "Neutral")
        return sentiment, float(result['score'])
    except Exception as e:
        logger.error(f"Error analyzing sentiment: {str(e)}")
        return "Neutral", 0.0


def convert_voice_to_text(audio_file):
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(audio_file) as source:
            audio_data = recognizer.record(source)
            text = recognizer.recognize_google(audio_data)
            return text
    except sr.UnknownValueError:
        logger.warning("Speech recognition could not understand audio")
        return None
    except sr.RequestError as e:
        logger.error(f"Speech recognition error: {str(e)}")
        return None
    except Exception as e:
        logger.error(f"Error in voice conversion: {str(e)}")
        return None


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    try:
        user_input = request.json.get("message", "").strip()
        if not user_input:
            return jsonify({"error": "Empty message"}), 400

        sentiment, score = analyze_sentiment(user_input)
        response = generate_response(user_input)

        conversation_history.add_interaction(user_input, response, sentiment)

        return jsonify({
            "input_text": user_input,
            "classification": sentiment,
            "score": score,
            "response": response,
            "timestamp": datetime.now().isoformat()
        })
    except Exception as e:
        logger.error(f"Error in chat endpoint: {str(e)}")
        return jsonify({"error": "Internal server error"}), 500


@app.route("/voice_chat", methods=["POST"])
def voice_chat():
    try:
        if 'audio' not in request.files:
            return jsonify({"error": "No audio file provided"}), 400

        audio_file = request.files['audio']
        if audio_file.filename == '':
            return jsonify({"error": "No selected file"}), 400

        filename = secure_filename(audio_file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        audio_file.save(filepath)

        try:
            user_input = convert_voice_to_text(filepath)
            if not user_input:
                return jsonify({"error": "Could not understand audio"}), 400

            sentiment, score = analyze_sentiment(user_input)
            response = generate_response(user_input)

            conversation_history.add_interaction(user_input, response, sentiment)

            return jsonify({
                "input_text": user_input,
                "classification": sentiment,
                "score": score,
                "response": response,
                "timestamp": datetime.now().isoformat()
            })
        finally:
            # Clean up the temporary file
            if os.path.exists(filepath):
                os.remove(filepath)

    except Exception as e:
        logger.error(f"Error in voice_chat endpoint: {str(e)}")
        return jsonify({"error": "Internal server error"}), 500


@app.route("/chat_history", methods=["GET"])
def get_chat_history():
    return jsonify(conversation_history.get_history())


if __name__ == "__main__":
    app.run(debug=False, host='0.0.0.0', port=int(os.environ.get('PORT', 5000)))