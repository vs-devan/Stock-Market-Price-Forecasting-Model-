import streamlit as st
import pandas as pd
import numpy as np
import pickle
import yfinance as yf
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import requests
from datetime import datetime, timedelta
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Stock Market Forecaster",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .bullish {
        color: #00ff00;
        font-weight: bold;
    }
    .bearish {
        color: #ff0000;
        font-weight: bold;
    }
    .neutral {
        color: #ffa500;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

class StreamlitForecaster:
    def __init__(self):
        self.model_data = None
        self.symbol = None
        self.current_data = None
        self.news_api_key = st.secrets.get("NEWS_API_KEY", "YOUR_NEWS_API_KEY")
    
    def load_model(self, model_file):
        """Load the trained model from pickle file"""
        try:
            with open(model_file, 'rb') as f:
                self.model_data = pickle.load(f)
            self.symbol = self.model_data['symbol']
            return True
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return False
    
    def get_current_price(self):
        """Get current stock price"""
        try:
            ticker = yf.Ticker(self.symbol)
            current_data = ticker.history(period="1d", interval="1m")
            if not current_data.empty:
                return current_data['Close'].iloc[-1]
            else:
                # Fallback to last available price
                ticker_info = ticker.info
                return ticker_info.get('currentPrice', ticker_info.get('regularMarketPrice', 0))
        except:
            return self.model_data['last_price']
    
    def fetch_recent_data(self, days=7):
        """Fetch recent stock data"""
        try:
            ticker = yf.Ticker(self.symbol)
            end_date = datetime.now()
            start_date = end_date - timedelta(days=days)
            
            data = ticker.history(start=start_date, end=end_date)
            return data
        except:
            return None
    
    def get_stock_info(self):
        """Get basic stock information"""
        try:
            ticker = yf.Ticker(self.symbol)
            info = ticker.info
            return {
                'name': info.get('longName', self.symbol),
                'sector': info.get('sector', 'N/A'),
                'market_cap': info.get('marketCap', 'N/A'),
                'pe_ratio': info.get('trailingPE', 'N/A'),
                'dividend_yield': info.get('dividendYield', 'N/A'),
                'beta': info.get('beta', 'N/A'),
                '52_week_high': info.get('fiftyTwoWeekHigh', 'N/A'),
                '52_week_low': info.get('fiftyTwoWeekLow', 'N/A')
            }
        except:
            return {
                'name': self.symbol,
                'sector': 'N/A',
                'market_cap': 'N/A',
                'pe_ratio': 'N/A',
                'dividend_yield': 'N/A',
                'beta': 'N/A',
                '52_week_high': 'N/A',
                '52_week_low': 'N/A'
            }
    
    def fetch_news_sentiment(self, days_back=7):
        """Fetch latest news and calculate sentiment"""
        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=days_back)
            
            url = "https://newsapi.org/v2/everything"
            params = {
                'q': f"{self.symbol} OR stock market OR economy",
                'from': start_date.strftime('%Y-%m-%d'),
                'to': end_date.strftime('%Y-%m-%d'),
                'sortBy': 'relevancy',
                'apiKey': self.news_api_key,
                'language': 'en',
                'pageSize': 20
            }
            
            response = requests.get(url, params=params, timeout=10)
            news_data = response.json()
            
            if news_data.get('status') == 'ok':
                articles = news_data['articles']
                sentiments = []
                analyzer = SentimentIntensityAnalyzer()
                
                processed_articles = []
                for article in articles[:10]:  # Process top 10 articles
                    title = article.get('title', '')
                    description = article.get('description', '')
                    text = f"{title} {description}"
                    
                    if text.strip():
                        # Calculate sentiment
                        vader_score = analyzer.polarity_scores(text)['compound']
                        blob = TextBlob(text)
                        textblob_score = blob.sentiment.polarity
                        avg_sentiment = (vader_score + textblob_score) / 2
                        
                        sentiments.append(avg_sentiment)
                        processed_articles.append({
                            'title': title,
                            'description': description,
                            'url': article.get('url', ''),
                            'published': article.get('publishedAt', ''),
                            'sentiment': avg_sentiment,
                            'source': article.get('source', {}).get('name', '')
                        })
                
                overall_sentiment = np.mean(sentiments) if sentiments else 0
                return overall_sentiment, processed_articles
            else:
                return 0, []
        except Exception as e:
            st.warning(f"Could not fetch news data: {e}")
            return 0, []
    
    def calculate_updated_predictions(self, current_price, sentiment_score):
        """Update predictions based on current price and sentiment"""
        if self.model_data and 'predictions' in self.model_data:
            predictions = self.model_data['predictions'].copy()
            
            # Adjust predictions based on current price deviation
            last_price = self.model_data['last_price']
            price_change_ratio = current_price / last_price
            
            # Apply price adjustment
            predictions['adjusted_forecast'] *= price_change_ratio
            
            # Apply sentiment adjustment
            sentiment_adjustment = sentiment_score * 0.05  # 5% max adjustment
            predictions['final_forecast'] = predictions['adjusted_forecast'] * (1 + sentiment_adjustment)
            
            return predictions
        return None
    
    def calculate_trading_signals(self, current_price, predictions):
        """Calculate trading recommendations"""
        if predictions is None:
            return None
        
        forecast_prices = predictions['final_forecast'].values
        dates = predictions['date'].values
        
        # Find optimal points
        max_price_idx = np.argmax(forecast_prices)
        min_price_idx = np.argmin(forecast_prices)
        
        max_price = forecast_prices[max_price_idx]
        min_price = forecast_prices[min_price_idx]
        
        # Determine recommendation
        if current_price < forecast_prices[0]:  # Price expected to rise
            recommendation = "BUY"
            confidence = min(95, abs((forecast_prices[0] - current_price) / current_price * 200))
            target_price = max_price
            target_date = dates[max_price_idx]
            potential_profit = ((target_price - current_price) / current_price) * 100
        elif current_price > forecast_prices[-1]:  # Price expected to fall
            recommendation = "SELL"
            confidence = min(95, abs((current_price - forecast_prices[-1]) / current_price * 200))
            target_price = min_price
            target_date = dates[min_price_idx]
            potential_profit = ((current_price - target_price) / current_price) * 100
        else:
            recommendation = "HOLD"
            confidence = 60
            target_price = forecast_prices[-1]
            target_date = dates[-1]
            potential_profit = ((target_price - current_price) / current_price) * 100
        
        return {
            'recommendation': recommendation,
            'confidence': confidence,
            'target_price': target_price,
            'target_date': target_date,
            'potential_profit': potential_profit,
            'max_profit_potential': ((max_price - current_price) / current_price) * 100,
            'risk_level': 'Low' if confidence > 80 else 'Medium' if confidence > 60 else 'High'
        }

def main():
    # Header
    st.markdown('<h1 class="main-header">📈 AI Stock Market Forecaster</h1>', unsafe_allow_html=True)
    st.markdown("### Hybrid ARIMA + LSTM with Sentiment Analysis")
    
    # Sidebar
    st.sidebar.header("🔧 Configuration")
    
    # File upload
    uploaded_file = st.sidebar.file_uploader(
        "Upload trained model (.pkl)", 
        type=['pkl'],
        help="Upload the model file created in Google Colab"
    )
    
    if uploaded_file is not None:
        # Save uploaded file temporarily
        with open("AAPL_forecaster.pkl", "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        # Initialize forecaster
        forecaster = StreamlitForecaster()
        
        if forecaster.load_model("AAPL_forecaster.pkl"):
            st.sidebar.success(f"✅ Model loaded: {forecaster.symbol}")
            
            # Investment amount
            investment_amount = st.sidebar.number_input(
                "Investment Amount ($)", 
                min_value=100, 
                max_value=100000, 
                value=1000,
                step=100
            )
            
            # Refresh data
            if st.sidebar.button("🔄 Refresh Data"):
                st.cache_data.clear()
            
            # Main content
            col1, col2