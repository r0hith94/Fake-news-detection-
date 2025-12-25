# from flask import Flask, request, jsonify
# from flask_cors import CORS
# import tensorflow as tf
# from tensorflow.keras.models import load_model
# from tensorflow.keras.preprocessing.sequence import pad_sequences
# import pickle
# import numpy as np

# app = Flask(__name__)
# CORS(app)  # Allow requests from frontend

# # Load model and tokenizer when server starts
# print("Loading model...")
# model = load_model('fake_news_model .h5')
# print("Model loaded successfully!")

# print("Loading tokenizer...")
# with open('tokenizer .pkl', 'rb') as f:
#     tokenizer = pickle.load(f)
# print("Tokenizer loaded successfully!")

# MAX_LEN = 300

# @app.route('/')
# def home():
#     return "Fake News Detection API is running!"

# @app.route('/predict', methods=['POST'])
# def predict():
#     try:
#         # Get data from request
#         data = request.get_json()
#         text = data.get('text', '')
        
#         if not text:
#             return jsonify({'error': 'No text provided'}), 400
        
#         # Preprocess text
#         sequence = tokenizer.texts_to_sequences([text])
#         padded = pad_sequences(sequence, maxlen=MAX_LEN, padding='post')
        
#         # Make prediction
#         prediction = model.predict(padded, verbose=0)[0][0]
        
#         # Debug: print raw prediction
#         print(f"\n{'='*50}")
#         print(f"Raw prediction score: {prediction:.6f}")
#         print(f"{'='*50}\n")
        
#         # Convert to label
#         # Model is overfitted and pushes scores very low
#         # We need to examine the relative scores rather than absolute threshold
#         # Lower scores = FAKE (0), Higher scores = REAL (1)
#         # Since all scores are very low, we'll use a much lower threshold
#         threshold = 0.01  # Adjusted threshold for overfitted model
        
#         is_fake = prediction < threshold
        
#         # Calculate confidence based on how far from threshold
#         if is_fake:
#             confidence = min(100, (1 - (prediction / threshold)) * 100)
#         else:
#             confidence = min(100, ((prediction - threshold) / (1 - threshold)) * 100)
        
#         result = {
#             'prediction': 'FAKE' if is_fake else 'REAL',
#             'confidence': round(confidence, 2),
#             'raw_score': float(prediction)
#         }
        
#         print(f"Predicted: {result['prediction']} (confidence: {result['confidence']}%)")
        
#         return jsonify(result)
    
#     except Exception as e:
#         return jsonify({'error': str(e)}), 500

# if __name__ == '__main__':
#     app.run(debug=True, port=5000)




from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import numpy as np

app = Flask(__name__)
CORS(app)  # Allow requests from frontend

# Load model and tokenizer when server starts
print("Loading model...")
model = load_model('fake_news_model .h5')
print("Model loaded successfully!")

print("Loading tokenizer...")
with open('tokenizer .pkl', 'rb') as f:
    tokenizer = pickle.load(f)
print("Tokenizer loaded successfully!")

MAX_LEN = 300

@app.route('/')
def home():
    return "Fake News Detection API is running!"

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from request
        data = request.get_json()
        text = data.get('text', '')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        # Preprocess text
        sequence = tokenizer.texts_to_sequences([text])
        padded = pad_sequences(sequence, maxlen=MAX_LEN, padding='post')
        
        # Make prediction
        pred_array = model.predict(padded, verbose=0)
        prediction = float(pred_array[0][0])
        
        # Debug: print raw prediction
        print(f"\n{'='*50}")
        print(f"Raw prediction score: {prediction:.6f}")
        print(f"{'='*50}\n")
        
        # Convert to label
        # Model trained with: FAKE = 0, REAL = 1
        # So: score close to 0 = FAKE, score close to 1 = REAL
        is_fake = prediction < 0.5
        
        # Calculate confidence
        if is_fake:
            # Score is below 0.5, so it's predicting FAKE
            # Closer to 0 = more confident
            confidence = (0.5 - prediction) / 0.5 * 100.0
        else:
            # Score is above 0.5, so it's predicting REAL
            # Closer to 1 = more confident
            confidence = (prediction - 0.5) / 0.5 * 100.0
        
        # Ensure confidence is between 0-100
        confidence = min(100.0, max(0.0, confidence))
        
        # Create result dictionary with explicit types
        result = {
            'prediction': 'FAKE' if is_fake else 'REAL',
            'confidence': round(confidence, 2),
            'raw_score': round(prediction, 6)
        }
        
        print(f"Predicted: {result['prediction']} (confidence: {result['confidence']}%)")
        print(f"Sending result: {result}\n")
        
        return jsonify(result), 200
    
    except Exception as e:
        print(f"\n{'='*50}")
        print(f"ERROR OCCURRED: {str(e)}")
        print(f"{'='*50}\n")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)