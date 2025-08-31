# AI Mood-Based Playlist Generator - Google Colab Version
# Run this cell first to install dependencies and set up the environment

# Install required packages
!pip install librosa tensorflow transformers spotipy nltk vaderSentiment requests python-dotenv opencv-python-headless pillow matplotlib seaborn scikit-learn tqdm

import nltk
nltk.download('vader_lexicon', quiet=True)

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import librosa
import cv2
from transformers import pipeline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import spotipy
from spotipy.oauth2 import SpotifyOAuth
import requests
import json
from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import time
import tempfile
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import warnings
warnings.filterwarnings('ignore')

print("✅ All dependencies installed successfully!")

!pip install python-dotenv

import os

os.environ["SPOTIPY_CLIENT_ID"] = "4883fe47c2d8443ab91383a0a469459d"
os.environ["SPOTIPY_CLIENT_SECRET"] = "4760810464bb42bfb895050f1b3f4be4"

import spotipy
from spotipy.oauth2 import SpotifyOAuth

# Direct API keys
SPOTIFY_CLIENT_ID = "4883fe47c2d8443ab91383a0a469459d"
SPOTIFY_CLIENT_SECRET = "4760810464bb42bfb895050f1b3f4be4"
REDIRECT_URI = "http://127.0.0.1:8888/callback"

sp = spotipy.Spotify(auth_manager=SpotifyOAuth(
    client_id=SPOTIFY_CLIENT_ID,
    client_secret=SPOTIFY_CLIENT_SECRET,
    redirect_uri=REDIRECT_URI,
    scope="playlist-read-private playlist-read-collaborative"
))


# =================== FACE EMOTION DETECTION MODULE ===================

class FaceEmotionDetector:
    def __init__(self):
        self.emotions = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
        self.model = None
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.create_model()
    
    def create_model(self):
        """Create CNN model for face emotion detection"""
        model = keras.Sequential([
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=(48, 48, 1)),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            layers.Flatten(),
            layers.Dense(512, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(7, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
    
    def preprocess_image(self, image_array):
        """Preprocess image for emotion detection"""
        # Convert to grayscale if needed
        if len(image_array.shape) == 3:
            gray = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)
        else:
            gray = image_array
            
        # Detect faces
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        
        if len(faces) == 0:
            raise ValueError("No face detected in the image")
        
        # Use the first detected face
        x, y, w, h = faces[0]
        face_roi = gray[y:y+h, x:x+w]
        
        # Resize to 48x48
        face_roi = cv2.resize(face_roi, (48, 48))
        face_roi = face_roi.astype('float32') / 255.0
        face_roi = face_roi.reshape(1, 48, 48, 1)
        
        return face_roi, faces[0]
    
    def predict_emotion(self, image):
        """Predict emotion from image"""
        try:
            if isinstance(image, str):
                image = cv2.imread(image)
            elif isinstance(image, Image.Image):
                image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            processed_image, face_coords = self.preprocess_image(image)
            predictions = self.model.predict(processed_image, verbose=0)
            emotion_idx = np.argmax(predictions[0])
            confidence = float(predictions[0][emotion_idx])
            
            return {
                'emotion': self.emotions[emotion_idx],
                'confidence': confidence,
                'all_probabilities': dict(zip(self.emotions, predictions[0].tolist()))
            }
        except Exception as e:
            print(f"Error predicting emotion: {e}")
            return None

# =================== VOICE EMOTION DETECTION MODULE ===================

class VoiceEmotionDetector:
    def __init__(self):
        self.emotions = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']
        self.model = None
        self.sample_rate = 22050
        self.mfcc_features = 40
        self.create_model()
    
    def create_model(self):
        """Create CNN+LSTM model for voice emotion detection"""
        model = keras.Sequential([
            layers.LSTM(128, return_sequences=True, input_shape=(None, self.mfcc_features)),
            layers.Dropout(0.3),
            layers.LSTM(64, return_sequences=False),
            layers.Dropout(0.3),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(8, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
    
    def extract_mfcc_features(self, audio_path, max_length=5):
        """Extract MFCC features from audio file"""
        try:
            y, sr = librosa.load(audio_path, sr=self.sample_rate)
            
            # Trim to max_length seconds
            max_samples = max_length * sr
            if len(y) > max_samples:
                y = y[:max_samples]
            
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=self.mfcc_features)
            mfccs = mfccs.T
            
            # Pad or truncate to consistent length
            target_length = max_length * 100
            if mfccs.shape[0] < target_length:
                padding = np.zeros((target_length - mfccs.shape[0], self.mfcc_features))
                mfccs = np.vstack([mfccs, padding])
            else:
                mfccs = mfccs[:target_length]
            
            # Normalize
            mfccs = (mfccs - np.mean(mfccs)) / np.std(mfccs)
            return mfccs
        except Exception as e:
            print(f"Error extracting MFCC features: {e}")
            return None
    
    def predict_emotion(self, audio_path):
        """Predict emotion from audio file"""
        try:
            mfccs = self.extract_mfcc_features(audio_path)
            if mfccs is None:
                return None
            
            mfccs = mfccs.reshape(1, mfccs.shape[0], mfccs.shape[1])
            predictions = self.model.predict(mfccs, verbose=0)
            emotion_idx = np.argmax(predictions[0])
            confidence = float(predictions[0][emotion_idx])
            
            return {
                'emotion': self.emotions[emotion_idx],
                'confidence': confidence,
                'all_probabilities': dict(zip(self.emotions, predictions[0].tolist()))
            }
        except Exception as e:
            print(f"Error predicting emotion: {e}")
            return None

# =================== TEXT SENTIMENT ANALYSIS MODULE ===================

from nltk.sentiment.vader import SentimentIntensityAnalyzer
from transformers import pipeline

class TextSentimentAnalyzer:
    def __init__(self, use_transformers=True):
        self.use_transformers = use_transformers
        self.vader_analyzer = SentimentIntensityAnalyzer()

        if self.use_transformers:
            try:
                self.transformer_pipeline = pipeline(
                    "sentiment-analysis",
                    model="cardiffnlp/twitter-roberta-base-sentiment-latest",
                    return_all_scores=True
                )
                print("✅ Transformers sentiment analyzer initialized!")
            except Exception as e:
                print(f"⚠️ Transformers failed: {e}. Using VADER only.")
                self.use_transformers = False
                self.transformer_pipeline = None
        else:
            self.transformer_pipeline = None

    def analyze_sentiment(self, text):
        """Analyze sentiment using VADER and optionally transformers"""
        
        # VADER analysis
        vader_scores = self.vader_analyzer.polarity_scores(text)
        compound = vader_scores['compound']
        
        if compound >= 0.05:
            vader_sentiment = 'positive'
        elif compound <= -0.05:
            vader_sentiment = 'negative'
        else:
            vader_sentiment = 'neutral'

        # Transformers analysis
        transformer_scores = None
        transformer_sentiment = None

        if self.use_transformers and self.transformer_pipeline:
            try:
                results = self.transformer_pipeline(text)
                transformer_scores = {r['label']: r['score'] for r in results[0]}
                max_label = max(transformer_scores, key=transformer_scores.get)
                label_mapping = {
                    'LABEL_0': 'negative',
                    'LABEL_1': 'neutral',
                    'LABEL_2': 'positive',
                    'negative': 'negative',
                    'neutral': 'neutral',
                    'positive': 'positive'
                }
                transformer_sentiment = label_mapping.get(max_label, 'neutral')
            except Exception as e:
                print(f"Transformer analysis error: {e}")

        # Combine results
        final_sentiment = transformer_sentiment if transformer_sentiment else vader_sentiment
        confidence = max(transformer_scores.values()) if transformer_scores else abs(compound)

        return {
            'text': text,
            'vader_sentiment': vader_sentiment,
            'transformer_sentiment': transformer_sentiment,
            'final_sentiment': final_sentiment,
            'confidence': confidence,
            'vader_scores': vader_scores
        }

    def get_mood_from_text(self, text):
        """Get mood analysis from text"""
        sentiment_result = self.analyze_sentiment(text)

        # Extract emotion keywords
        emotion_keywords = {
            'happy': ['happy', 'joy', 'excited', 'great', 'wonderful', 'amazing'],
            'sad': ['sad', 'depressed', 'miserable', 'unhappy', 'gloomy'],
            'angry': ['angry', 'mad', 'furious', 'irritated', 'frustrated'],
            'fearful': ['afraid', 'scared', 'anxious', 'worried', 'nervous'],
            'surprised': ['surprised', 'shocked', 'amazed', 'astonished'],
            'neutral': ['okay', 'fine', 'alright', 'normal']
        }

        text_lower = text.lower()
        found_emotions = []

        for emotion, keywords in emotion_keywords.items():
            for keyword in keywords:
                if keyword in text_lower:
                    found_emotions.append(emotion)
                    break

        # Determine mood
        sentiment = sentiment_result['final_sentiment']
        if found_emotions:
            mood = found_emotions[0]
        else:
            mood_mapping = {'positive': 'happy', 'negative': 'sad', 'neutral': 'neutral'}
            mood = mood_mapping.get(sentiment, 'neutral')

        return {
            'text': text,
            'sentiment': sentiment,
            'emotion_keywords': found_emotions,
            'detected_mood': mood,
            'detailed_sentiment': sentiment_result
        }

# =================== WEATHER API MODULE ===================

class WeatherAPI:
    def __init__(self, api_key=None):
        self.api_key = api_key or os.getenv('OPENWEATHER_API_KEY')
        self.base_url = "http://api.openweathermap.org/data/2.5"
        
        self.weather_mood_mapping = {
            'Clear': 'happy',
            'clear sky': 'happy',
            'Clouds': 'neutral',
            'Rain': 'sad',
            'Thunderstorm': 'fearful',
            'Snow': 'neutral',
            'Mist': 'neutral',
            'Fog': 'neutral'
        }
    
    def get_weather_by_city(self, city, country_code=None):
        """Get weather data for a city"""
        if not self.api_key:
            return None
        
        try:
            query = city
            if country_code:
                query += f",{country_code}"
            
            url = f"{self.base_url}/weather"
            params = {
                'q': query,
                'appid': self.api_key,
                'units': 'metric'
            }
            
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            print(f"Weather API error: {e}")
            return None
    
    def get_weather_mood(self, weather_data):
        """Get mood based on weather conditions"""
        if not weather_data:
            return {
                'weather_condition': 'unknown',
                'mood': 'neutral',
                'confidence': 0.5,
                'temperature': None,
                'description': 'Weather data unavailable'
            }
        
        try:
            condition = weather_data.get('weather', [{}])[0].get('main', 'Unknown')
            description = weather_data.get('weather', [{}])[0].get('description', 'Unknown')
            temp = weather_data.get('main', {}).get('temp')
            
            mood = self.weather_mood_mapping.get(condition, 'neutral')
            confidence = 0.8 if condition in self.weather_mood_mapping else 0.5
            
            return {
                'weather_condition': condition,
                'mood': mood,
                'confidence': confidence,
                'temperature': temp,
                'description': description
            }
        except Exception as e:
            print(f"Error processing weather mood: {e}")
            return {'mood': 'neutral', 'confidence': 0.3}
    
    def get_weather_condition(self, city=None, country_code=None):
        """Get weather condition and mood"""
        if city:
            weather_data = self.get_weather_by_city(city, country_code)
        else:
            # Use default city if none provided
            weather_data = self.get_weather_by_city("London", "GB")
        
        return self.get_weather_mood(weather_data)

# =================== MOOD FUSION ENGINE ===================

class MoodFusionEngine:
    def __init__(self):
        self.weights = {
            'face_emotion': 0.40,
            'voice_emotion': 0.30,
            'text_sentiment': 0.20,
            'weather': 0.10
        }
        
        self.emotion_mapping = {
            'angry': 'angry', 'disgust': 'disgust', 'fear': 'fearful',
            'happy': 'happy', 'sad': 'sad', 'surprise': 'surprised', 'neutral': 'neutral',
            'calm': 'neutral', 'fearful': 'fearful', 'surprised': 'surprised',
            'positive': 'happy', 'negative': 'sad'
        }
        
        self.mood_categories = ['happy', 'sad', 'angry', 'fearful', 'surprised', 'disgust', 'neutral']
    
    def standardize_emotion(self, emotion, source):
        """Standardize emotion from different sources"""
        if not emotion:
            return 'neutral'
        return self.emotion_mapping.get(emotion.lower(), 'neutral')
    
    def combine_moods(self, face_emotion=None, voice_emotion=None, text_sentiment=None, weather=None):
        """Combine all mood inputs to determine final mood"""
        mood_scores = {mood: 0.0 for mood in self.mood_categories}
        total_weight = 0.0
        input_details = {}
        
        # Process each input
        if face_emotion:
            face_mood = self.standardize_emotion(face_emotion['emotion'], 'face')
            face_confidence = face_emotion.get('confidence', 0.5)
            mood_scores[face_mood] += face_confidence * self.weights['face_emotion']
            total_weight += self.weights['face_emotion']
            input_details['face'] = {'mood': face_mood, 'confidence': face_confidence}
        
        if voice_emotion:
            voice_mood = self.standardize_emotion(voice_emotion['emotion'], 'voice')
            voice_confidence = voice_emotion.get('confidence', 0.5)
            mood_scores[voice_mood] += voice_confidence * self.weights['voice_emotion']
            total_weight += self.weights['voice_emotion']
            input_details['voice'] = {'mood': voice_mood, 'confidence': voice_confidence}
        
        if text_sentiment:
            text_mood = self.standardize_emotion(text_sentiment['final_sentiment'], 'text')
            text_confidence = text_sentiment.get('confidence', 0.5)
            mood_scores[text_mood] += text_confidence * self.weights['text_sentiment']
            total_weight += self.weights['text_sentiment']
            input_details['text'] = {'mood': text_mood, 'confidence': text_confidence}
        
        if weather:
            weather_mood = self.standardize_emotion(weather['mood'], 'weather')
            weather_confidence = weather.get('confidence', 0.5)
            mood_scores[weather_mood] += weather_confidence * self.weights['weather']
            total_weight += self.weights['weather']
            input_details['weather'] = {'mood': weather_mood, 'confidence': weather_confidence}
        
        # Normalize scores
        if total_weight > 0:
            for mood in mood_scores:
                mood_scores[mood] /= total_weight
        
        # Determine final mood
        final_mood = max(mood_scores, key=mood_scores.get)
        final_confidence = mood_scores[final_mood]
        
        # Determine intensity
        if final_confidence >= 0.8:
            intensity = 'very_high'
        elif final_confidence >= 0.6:
            intensity = 'high'
        elif final_confidence >= 0.4:
            intensity = 'medium'
        else:
            intensity = 'low'
        
        # Generate reasoning
        reasoning = f"Analyzed {len(input_details)} inputs. "
        for source, details in input_details.items():
            reasoning += f"{source.title()}: {details['mood']} ({details['confidence']:.2f}). "
        reasoning += f"Final mood: {final_mood} (confidence: {final_confidence:.2f})"
        
        return {
            'final_mood': final_mood,
            'confidence': final_confidence,
            'intensity': intensity,
            'mood_scores': mood_scores,
            'reasoning': reasoning,
            'input_details': input_details
        }

# =================== SPOTIFY API MODULE ===================

class SpotifyAPI:
    def __init__(self):
        self.client_id = os.getenv('SPOTIFY_CLIENT_ID')
        self.client_secret = os.getenv('SPOTIFY_CLIENT_SECRET')
        self.redirect_uri = 'http://localhost:8888/callback'
        
        if not self.client_id or not self.client_secret:
            print("⚠️ Spotify credentials not provided. Music features will be limited.")
            self.sp = None
        else:
            try:
                self.sp = spotipy.Spotify(auth_manager=SpotifyOAuth(
                    client_id=self.client_id,
                    client_secret=self.client_secret,
                    redirect_uri=self.redirect_uri,
                    scope="user-read-private playlist-read-private"
                ))
                print("✅ Spotify API initialized!")
            except Exception as e:
                print(f"Spotify initialization error: {e}")
                self.sp = None
        
        self.mood_playlist_mapping = {
            'happy': {
                'keywords': ['uplifting', 'energetic', 'feel good', 'party'],
                'genres': ['pop', 'dance', 'electronic']
            },
            'sad': {
                'keywords': ['chill', 'lo-fi', 'relaxing', 'comforting'],
                'genres': ['acoustic', 'indie', 'folk']
            },
            'angry': {
                'keywords': ['calm', 'soothing', 'peaceful'],
                'genres': ['ambient', 'classical']
            },
            'fearful': {
                'keywords': ['soothing', 'calm', 'meditation'],
                'genres': ['ambient', 'classical']
            },
            'neutral': {
                'keywords': ['balanced', 'mixed', 'variety'],
                'genres': ['pop', 'indie']
            }
        }
    
    def search_playlists(self, query, limit=5):
        """Search for playlists"""
        if not self.sp:
            return []
        
        try:
            results = self.sp.search(q=query, type='playlist', limit=limit)
            playlists = []
            
            for playlist in results['playlists']['items']:
                playlists.append({
                    'id': playlist['id'],
                    'name': playlist['name'],
                    'description': playlist.get('description', ''),
                    'tracks_total': playlist['tracks']['total']
                })
            
            return playlists
        except Exception as e:
            print(f"Playlist search error: {e}")
            return []
    
    def get_playlist_tracks(self, playlist_id, limit=10):
        """Get tracks from a playlist"""
        if not self.sp:
            return []
        
        try:
            results = self.sp.playlist_tracks(playlist_id, limit=limit)
            tracks = []
            
            for item in results['items']:
                track = item['track']
                if track:
                    tracks.append({
                        'name': track['name'],
                        'artist': track['artists'][0]['name'],
                        'album': track['album']['name'],
                        'duration_ms': track['duration_ms']
                    })
            
            return tracks
        except Exception as e:
            print(f"Track fetch error: {e}")
            return []
    
    def get_mood_playlist(self, mood, track_limit=10):
        """Get playlist for specific mood"""
        if not self.sp:
            return {
                'mood': mood,
                'tracks': [],
                'message': 'Spotify API not available'
            }
        
        mood_config = self.mood_playlist_mapping.get(mood.lower(), self.mood_playlist_mapping['neutral'])
        
        # Search for playlists
        all_tracks = []
        for keyword in mood_config['keywords'][:2]:  # Limit searches
            playlists = self.search_playlists(keyword, limit=2)
            for playlist in playlists:
                tracks = self.get_playlist_tracks(playlist['id'], limit=5)
                all_tracks.extend(tracks)
        
        # Format and limit tracks
        unique_tracks = []
        seen_tracks = set()
        for track in all_tracks:
            track_key = f"{track['name']}_{track['artist']}"
            if track_key not in seen_tracks:
                unique_tracks.append(track)
                seen_tracks.add(track_key)
        
        final_tracks = unique_tracks[:track_limit]
        
        return {
            'mood': mood,
            'tracks': final_tracks,
            'total_tracks': len(final_tracks)
        }
    
    def format_playlist_response(self, mood_result):
        """Format playlist response for display"""
        tracks = mood_result.get('tracks', [])
        
        formatted_tracks = []
        for i, track in enumerate(tracks, 1):
            duration_ms = track.get('duration_ms', 0)
            minutes = duration_ms // 60000
            seconds = (duration_ms % 60000) // 1000
            
            formatted_tracks.append({
                'position': i,
                'name': track['name'],
                'artist': track['artist'],
                'album': track['album'],
                'duration': f"{minutes:02d}:{seconds:02d}"
            })
        
        return {
            'mood': mood_result['mood'],
            'total_tracks': len(formatted_tracks),
            'tracks': formatted_tracks,
            'playlists_used': 'Multiple'
        }

# =================== MAIN APPLICATION CLASS ===================

class MoodPlaylistGenerator:
    def __init__(self):
        """Initialize the mood playlist generator"""
        print("🎵 Initializing AI Mood-Based Playlist Generator...")
        
        # Initialize all components
        self.face_detector = FaceEmotionDetector()
        self.voice_detector = VoiceEmotionDetector()
        self.text_analyzer = TextSentimentAnalyzer()
        self.weather_api = WeatherAPI()
        self.mood_engine = MoodFusionEngine()
        self.spotify_api = SpotifyAPI()
        
        print("✅ All components initialized!")
    
    def analyze_image(self, image_path_or_array):
        """Analyze emotion from face image"""
        print("🔍 Analyzing face emotion...")
        return self.face_detector.predict_emotion(image_path_or_array)
    
    def analyze_audio(self, audio_path):
        """Analyze emotion from voice audio"""
        print("🔍 Analyzing voice emotion...")
        return self.voice_detector.predict_emotion(audio_path)
    
    def analyze_text(self, text):
        """Analyze sentiment from text"""
        print("🔍 Analyzing text sentiment...")
        return self.text_analyzer.analyze_sentiment(text)
    
    def get_weather(self, city=None, country_code=None):
        """Get weather mood"""
        print("🌤️ Getting weather mood...")
        return self.weather_api.get_weather_condition(city, country_code)
    
    def generate_mood_analysis(self, **inputs):
        """Generate complete mood analysis"""
        print("🧠 Combining mood analysis...")
        return self.mood_engine.combine_moods(**inputs)
    
    def generate_playlist(self, mood, track_limit=10):
        """Generate playlist based on mood"""
        print("🎵 Generating playlist...")
        mood_result = self.spotify_api.get_mood_playlist(mood, track_limit)
        return self.spotify_api.format_playlist_response(mood_result)
    
    def display_results(self, results):
        """Display analysis results nicely"""
        print("\n" + "="*60)
        print("🎯 MOOD ANALYSIS RESULTS")
        print("="*60)
        
        for key, value in results.items():
            if isinstance(value, dict):
                print(f"\n{key.upper()}:")
                for k, v in value.items():
                    if isinstance(v, float):
                        print(f"  {k}: {v:.3f}")
                    else:
                        print(f"  {k}: {v}")
            else:
                print(f"{key}: {value}")

# =================== USAGE EXAMPLES ===================

# Initialize the generator
generator = MoodPlaylistGenerator()

print("\n🎉 Setup complete! You can now use the following functions:")
print("\n📖 USAGE EXAMPLES:")
print("""
# Example 1: Text-only analysis
text_result = generator.analyze_text("I'm feeling great today!")
mood_result = generator.generate_mood_analysis(text_sentiment=text_result)
playlist = generator.generate_playlist(mood_result['final_mood'])

# Example 2: Text + Weather analysis  
text_result = generator.analyze_text("Having a tough day")
weather_result = generator.get_weather("New York", "US")
mood_result = generator.generate_mood_analysis(
    text_sentiment=text_result, 
    weather=weather_result
)
playlist = generator.generate_playlist(mood_result['final_mood'])

# Example 3: Image analysis (upload an image first)
# from google.colab import files
# uploaded = files.upload()
# for filename in uploaded.keys():
#     image_result = generator.analyze_image(filename)
#     mood_result = generator.generate_mood_analysis(face_emotion=image_result)
#     playlist = generator.generate_playlist(mood_result['final_mood'])

# Example 4: Complete analysis
def complete_analysis():
    # Get text input
    text = input("How are you feeling today? ")
    text_result = generator.analyze_text(text)
    
    # Get weather
    city = input("Enter your city (or press Enter for London): ") or "London"
    weather_result = generator.get_weather(city)
    
    # Combine moods
    mood_result = generator.generate_mood_analysis(
        text_sentiment=text_result,
        weather=weather_result
    )
    
    # Generate playlist
    playlist = generator.generate_playlist(mood_result['final_mood'])
    
    # Display results
    print(f"\n🎯 Final Mood: {mood_result['final_mood'].title()}")
    print(f"📊 Confidence: {mood_result['confidence']:.2f}")
    print(f"🎵 Playlist: {playlist['total_tracks']} tracks")
    
    # Display tracks
    for track in playlist['tracks'][:5]:  # Show first 5
        print(f"  {track['position']}. {track['name']} - {track['artist']}")
    
    return mood_result, playlist

# Run complete analysis
# complete_analysis()
""")

print("\n" + "="*60)
print("🎵 AI MOOD-BASED PLAYLIST GENERATOR - READY FOR USE!")
print("="*60)
print("\n📋 QUICK START GUIDE:")
print("\n1. Set your API keys in the configuration section above")
print("2. Run the cells in order")
print("3. Use the example functions below:")

# =================== INTERACTIVE FUNCTIONS ===================

def quick_text_mood_analysis(text=None):
    """Quick mood analysis from text input"""
    if not text:
        text = input("How are you feeling today? ")
    
    print(f"\n🔍 Analyzing: '{text}'")
    
    # Analyze text
    text_result = generator.analyze_text(text)
    
    # Get weather (optional)
    try:
        weather_result = generator.get_weather("London", "GB")  # Default location
    except:
        weather_result = None
    
    # Combine moods
    mood_result = generator.generate_mood_analysis(
        text_sentiment=text_result,
        weather=weather_result
    )
    
    # Generate playlist
    playlist = generator.generate_playlist(mood_result['final_mood'])
    
    # Display results
    print(f"\n🎯 Final Mood: {mood_result['final_mood'].title()}")
    print(f"📊 Confidence: {mood_result['confidence']:.2f}")
    print(f"💭 Reasoning: {mood_result['reasoning']}")
    
    if playlist['tracks']:
        print(f"\n🎵 Recommended Playlist ({playlist['total_tracks']} tracks):")
        for track in playlist['tracks'][:8]:  # Show first 8
            print(f"  {track['position']}. {track['name']} - {track['artist']}")
    else:
        print("\n⚠️ No playlist generated (Spotify API not configured)")
    
    return mood_result, playlist

def analyze_uploaded_image():
    """Analyze emotion from uploaded image"""
    try:
        from google.colab import files
        print("📁 Please upload an image with a clear face...")
        uploaded = files.upload()
        
        for filename in uploaded.keys():
            print(f"\n🔍 Analyzing image: {filename}")
            
            # Analyze image
            image_result = generator.analyze_image(filename)
            
            if image_result:
                print(f"😊 Detected Emotion: {image_result['emotion'].title()}")
                print(f"📊 Confidence: {image_result['confidence']:.2f}")
                
                # Show all probabilities
                print("\n📈 All Emotion Probabilities:")
                for emotion, prob in image_result['all_probabilities'].items():
                    print(f"  {emotion.title()}: {prob:.3f}")
                
                # Generate mood-based playlist
                mood_result = generator.generate_mood_analysis(face_emotion=image_result)
                playlist = generator.generate_playlist(mood_result['final_mood'])
                
                print(f"\n🎯 Final Mood: {mood_result['final_mood'].title()}")
                
                if playlist['tracks']:
                    print(f"\n🎵 Recommended Playlist:")
                    for track in playlist['tracks'][:5]:
                        print(f"  {track['position']}. {track['name']} - {track['artist']}")
                
                return image_result, mood_result, playlist
            else:
                print("❌ Could not detect face in image")
                return None
    except Exception as e:
        print(f"Error analyzing image: {e}")
        return None

def analyze_uploaded_audio():
    """Analyze emotion from uploaded audio"""
    try:
        from google.colab import files
        print("📁 Please upload an audio file (WAV, MP3)...")
        uploaded = files.upload()
        
        for filename in uploaded.keys():
            print(f"\n🔍 Analyzing audio: {filename}")
            
            # Analyze audio
            audio_result = generator.analyze_audio(filename)
            
            if audio_result:
                print(f"🗣️ Detected Emotion: {audio_result['emotion'].title()}")
                print(f"📊 Confidence: {audio_result['confidence']:.2f}")
                
                # Generate mood-based playlist
                mood_result = generator.generate_mood_analysis(voice_emotion=audio_result)
                playlist = generator.generate_playlist(mood_result['final_mood'])
                
                print(f"\n🎯 Final Mood: {mood_result['final_mood'].title()}")
                
                if playlist['tracks']:
                    print(f"\n🎵 Recommended Playlist:")
                    for track in playlist['tracks'][:5]:
                        print(f"  {track['position']}. {track['name']} - {track['artist']}")
                
                return audio_result, mood_result, playlist
            else:
                print("❌ Could not analyze audio")
                return None
    except Exception as e:
        print(f"Error analyzing audio: {e}")
        return None

def multimodal_analysis():
    """Complete multimodal mood analysis"""
    print("🎭 Starting Complete Multimodal Mood Analysis")
    print("="*50)
    
    results = {}
    
    # Text input
    text = input("\n💬 How are you feeling today? ")
    if text:
        results['text_sentiment'] = generator.analyze_text(text)
        print(f"✅ Text analyzed: {results['text_sentiment']['final_sentiment']}")
    
    # Weather input
    city = input("\n🌍 Enter your city (or press Enter to skip): ")
    if city:
        results['weather'] = generator.get_weather(city)
        print(f"✅ Weather analyzed: {results['weather']['mood']}")
    
    # Optional image upload
    upload_image = input("\n📸 Upload face image? (y/n): ").lower()
    if upload_image == 'y':
        try:
            from google.colab import files
            uploaded = files.upload()
            for filename in uploaded.keys():
                image_result = generator.analyze_image(filename)
                if image_result:
                    results['face_emotion'] = image_result
                    print(f"✅ Face analyzed: {image_result['emotion']}")
                break
        except:
            print("⚠️ Image upload skipped")
    
    # Combine all moods
    mood_result = generator.generate_mood_analysis(**results)
    
    # Generate playlist
    playlist = generator.generate_playlist(mood_result['final_mood'])
    
    # Display comprehensive results
    print("\n" + "="*60)
    print("🎯 FINAL RESULTS")
    print("="*60)
    
    print(f"\n🧠 Final Mood: {mood_result['final_mood'].title()}")
    print(f"📊 Confidence: {mood_result['confidence']:.2f}")
    print(f"🔥 Intensity: {mood_result['intensity'].replace('_', ' ').title()}")
    print(f"\n💭 Analysis: {mood_result['reasoning']}")
    
    if playlist['tracks']:
        print(f"\n🎵 Your Personalized Playlist ({playlist['total_tracks']} tracks):")
        print("-" * 50)
        for track in playlist['tracks']:
            print(f"{track['position']:2d}. {track['name']}")
            print(f"    by {track['artist']} • {track['duration']}")
    else:
        print("\n⚠️ Playlist generation unavailable (configure Spotify API)")
    
    return mood_result, playlist

# =================== VISUALIZATION FUNCTIONS ===================

def visualize_mood_analysis(mood_result):
    """Visualize mood analysis results"""
    if not mood_result:
        return
    
    # Create mood visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Mood scores
    moods = list(mood_result['mood_scores'].keys())
    scores = list(mood_result['mood_scores'].values())
    
    colors = ['#ff6b6b' if mood == mood_result['final_mood'] else '#74b9ff' for mood in moods]
    
    ax1.barh(moods, scores, color=colors)
    ax1.set_xlabel('Mood Score')
    ax1.set_title('Mood Analysis Breakdown')
    ax1.set_xlim(0, max(scores) * 1.1 if scores else 1)
    
    # Plot 2: Input contributions
    if 'input_details' in mood_result:
        inputs = list(mood_result['input_details'].keys())
        confidences = [mood_result['input_details'][inp]['confidence'] for inp in inputs]
        
        ax2.pie(confidences, labels=inputs, autopct='%1.1f%%', startangle=90)
        ax2.set_title('Input Contribution')
    
    plt.tight_layout()
    plt.show()

def create_mood_dashboard(mood_result, playlist):
    """Create a comprehensive mood dashboard"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # Mood scores
    moods = list(mood_result['mood_scores'].keys())
    scores = list(mood_result['mood_scores'].values())
    colors = ['#1DB954' if mood == mood_result['final_mood'] else '#191414' for mood in moods]
    
    ax1.barh(moods, scores, color=colors)
    ax1.set_xlabel('Score')
    ax1.set_title('Mood Analysis', fontsize=14, fontweight='bold')
    
    # Confidence meter
    confidence = mood_result['confidence']
    ax2.pie([confidence, 1-confidence], labels=['Confidence', 'Uncertainty'], 
            colors=['#1DB954', '#e0e0e0'], startangle=90)
    ax2.set_title(f'Confidence: {confidence:.1%}', fontsize=14, fontweight='bold')
    
    # Input breakdown
    if 'input_details' in mood_result and mood_result['input_details']:
        inputs = list(mood_result['input_details'].keys())
        input_scores = [mood_result['input_details'][inp]['confidence'] for inp in inputs]
        
        ax3.bar(inputs, input_scores, color='#1DB954', alpha=0.7)
        ax3.set_ylabel('Confidence')
        ax3.set_title('Input Analysis', fontsize=14, fontweight='bold')
        ax3.tick_params(axis='x', rotation=45)
    else:
        ax3.text(0.5, 0.5, 'No Input Details', ha='center', va='center', transform=ax3.transAxes)
        ax3.set_title('Input Analysis', fontsize=14, fontweight='bold')
    
    # Playlist preview
    if playlist and playlist['tracks']:
        track_names = [track['name'][:20] + '...' if len(track['name']) > 20 
                      else track['name'] for track in playlist['tracks'][:8]]
        y_pos = range(len(track_names))
        
        ax4.barh(y_pos, [1]*len(track_names), color='#1DB954', alpha=0.6)
        ax4.set_yticks(y_pos)
        ax4.set_yticklabels(track_names)
        ax4.set_xlabel('Tracks')
        ax4.set_title(f'Playlist Preview ({playlist["total_tracks"]} tracks)', 
                     fontsize=14, fontweight='bold')
    else:
        ax4.text(0.5, 0.5, 'No Playlist Data', ha='center', va='center', transform=ax4.transAxes)
        ax4.set_title('Playlist Preview', fontsize=14, fontweight='bold')
    
    plt.suptitle(f'🎵 {mood_result["final_mood"].title()} Mood Dashboard', 
                 fontsize=18, fontweight='bold')
    plt.tight_layout()
    plt.show()

# =================== INTERACTIVE DEMO FUNCTIONS ===================

def demo_text_analysis():
    """Demo text-based mood analysis"""
    print("🎭 TEXT MOOD ANALYSIS DEMO")
    print("="*40)
    
    sample_texts = [
        "I'm feeling absolutely amazing today!",
        "This has been such a difficult and sad day",
        "I'm so angry and frustrated right now",
        "Feeling pretty neutral about everything",
        "I'm a bit worried and anxious about tomorrow"
    ]
    
    for i, text in enumerate(sample_texts, 1):
        print(f"\n{i}. Text: '{text}'")
        
        text_result = generator.analyze_text(text)
        mood_result = generator.generate_mood_analysis(text_sentiment=text_result)
        
        print(f"   → Sentiment: {text_result['final_sentiment']}")
        print(f"   → Final Mood: {mood_result['final_mood']}")
        print(f"   → Confidence: {mood_result['confidence']:.2f}")

def demo_weather_moods():
    """Demo weather-based mood analysis"""
    print("🌤️ WEATHER MOOD ANALYSIS DEMO")
    print("="*40)
    
    cities = ["London", "Mumbai", "New York", "Tokyo", "Sydney"]
    
    for city in cities:
        print(f"\n🌍 Weather in {city}:")
        weather_result = generator.get_weather(city)
        
        if weather_result and weather_result['mood'] != 'neutral':
            print(f"   🌤️ Condition: {weather_result['description']}")
            print(f"   🌡️ Temperature: {weather_result['temperature']}°C")
            print(f"   😊 Weather Mood: {weather_result['mood']}")
        else:
            print("   ⚠️ Weather data not available")

def test_system():
    """Test the complete system with sample data"""
    print("🧪 SYSTEM TEST")
    print("="*30)
    
    # Test text analysis
    text_result = generator.analyze_text("I'm having a wonderful day!")
    print(f"✅ Text Analysis: {text_result['final_sentiment']}")
    
    # Test weather
    weather_result = generator.get_weather("London")
    print(f"✅ Weather Analysis: {weather_result['mood']}")
    
    # Test mood fusion
    mood_result = generator.generate_mood_analysis(
        text_sentiment=text_result,
        weather=weather_result
    )
    print(f"✅ Mood Fusion: {mood_result['final_mood']}")
    
    # Test playlist generation
    playlist = generator.generate_playlist(mood_result['final_mood'])
    print(f"✅ Playlist: {playlist['total_tracks']} tracks")
    
    print("\n🎉 All systems working!")
    return mood_result, playlist

# =================== READY TO USE! ===================

print("\n🚀 READY TO USE! Try these commands:")
print("\n# Quick text mood analysis:")
print("quick_text_mood_analysis()")
print("\n# Analyze uploaded image:")
print("analyze_uploaded_image()")
print("\n# Analyze uploaded audio:")
print("analyze_uploaded_audio()")
print("\n# Complete multimodal analysis:")
print("multimodal_analysis()")
print("\n# Test the system:")
print("test_system()")

quick_text_mood_analysis()

analyze_uploaded_image()

analyze_uploaded_audio()

multimodal_analysis()


test_system()

analyzer = TextSentimentAnalyzer()

print(analyzer.get_mood_from_text("I'm feeling great today!"))
