import yfinance as yf
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Import tensorflow
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    LSTM, Dense, Dropout, Bidirectional, 
    Input, BatchNormalization, Attention, 
    Concatenate, Layer
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

# --- Configuration ---
SEQUENCE_LENGTH = 60  # Use last 60 days of prices to predict the next day
TRAIN_SPLIT_PERCENT = 0.8
EPOCHS = 100  # Increased, but early stopping will prevent overfitting
BATCH_SIZE = 32
LEARNING_RATE = 0.001

# --- Technical Indicators ---
def calculate_rsi(data, window=14):
    """Calculate Relative Strength Index."""
    delta = data['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def calculate_macd(data, fast=12, slow=26, signal=9):
    """Calculate MACD indicator."""
    ema_fast = data['Close'].ewm(span=fast, adjust=False).mean()
    ema_slow = data['Close'].ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    histogram = macd - signal_line
    return macd, signal_line, histogram

def calculate_bollinger_bands(data, window=20, num_std=2):
    """Calculate Bollinger Bands."""
    sma = data['Close'].rolling(window=window).mean()
    std = data['Close'].rolling(window=window).std()
    upper_band = sma + (std * num_std)
    lower_band = sma - (std * num_std)
    return upper_band, sma, lower_band

def calculate_moving_averages(data):
    """Calculate various moving averages."""
    data['SMA_10'] = data['Close'].rolling(window=10).mean()
    data['SMA_20'] = data['Close'].rolling(window=20).mean()
    data['SMA_50'] = data['Close'].rolling(window=50).mean()
    data['EMA_10'] = data['Close'].ewm(span=10, adjust=False).mean()
    data['EMA_20'] = data['Close'].ewm(span=20, adjust=False).mean()
    return data

def add_technical_indicators(data):
    """Add all technical indicators to the dataframe."""
    df = data.copy()
    
    # RSI
    df['RSI'] = calculate_rsi(df)
    
    # MACD
    df['MACD'], df['MACD_Signal'], df['MACD_Hist'] = calculate_macd(df)
    
    # Bollinger Bands
    df['BB_Upper'], df['BB_Middle'], df['BB_Lower'] = calculate_bollinger_bands(df)
    
    # Moving Averages
    df = calculate_moving_averages(df)
    
    # Price changes
    df['Price_Change'] = df['Close'].pct_change()
    df['Volatility'] = df['Close'].rolling(window=10).std()
    
    # Volume indicators
    df['Volume_SMA'] = df['Volume'].rolling(window=10).mean()
    df['Volume_Ratio'] = df['Volume'] / df['Volume_SMA']
    
    # Drop NaN values
    df = df.dropna()
    
    return df

# --- Helper Functions ---
def load_data(ticker, start_date, end_date):
    """Loads stock data from Yahoo Finance."""
    try:
        data = yf.download(ticker, start=start_date, end=end_date, progress=False)
        if data.empty:
            return None
        # Flatten multi-index columns if present
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        return data
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def preprocess_data(data, use_features=True):
    """Prepares data for LSTM model: scaling and sequencing with optional technical indicators."""
    if use_features:
        # Add technical indicators
        df = add_technical_indicators(data)
        
        # Select features for the model
        feature_columns = ['Close', 'RSI', 'MACD', 'MACD_Signal', 'BB_Upper', 'BB_Lower',
                          'SMA_10', 'SMA_20', 'EMA_10', 'Price_Change', 'Volatility', 'Volume_Ratio']
        
        # Ensure all columns exist
        available_features = [col for col in feature_columns if col in df.columns]
        features = df[available_features].values
        
        # Scale all features
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_features = scaler.fit_transform(features)
        
        # Create a separate scaler for Close price only (for inverse transform later)
        close_scaler = MinMaxScaler(feature_range=(0, 1))
        close_scaler.fit_transform(df['Close'].values.reshape(-1, 1))
        
        X, y = [], []
        for i in range(SEQUENCE_LENGTH, len(scaled_features)):
            X.append(scaled_features[i-SEQUENCE_LENGTH:i])
            y.append(scaled_features[i, 0])  # Close price is first column
        
        X, y = np.array(X), np.array(y)
        n_features = X.shape[2]
        
        return X, y, close_scaler, scaled_features, n_features
    else:
        # Original simple preprocessing
        close_prices = data['Close'].values.reshape(-1, 1)
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_prices = scaler.fit_transform(close_prices)

        X, y = [], []
        for i in range(SEQUENCE_LENGTH, len(scaled_prices)):
            X.append(scaled_prices[i-SEQUENCE_LENGTH:i, 0])
            y.append(scaled_prices[i, 0])
        X, y = np.array(X), np.array(y)
        X = np.reshape(X, (X.shape[0], X.shape[1], 1))
        return X, y, scaler, scaled_prices, 1

def split_data(X, y):
    """Splits data into training and testing sets chronologically."""
    split_index = int(len(X) * TRAIN_SPLIT_PERCENT)
    X_train, X_test = X[:split_index], X[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]
    return X_train, X_test, y_train, y_test

def build_model(input_shape, model_type='advanced'):
    """Builds the LSTM model with various architectures."""
    
    if model_type == 'advanced':
        # Advanced Bidirectional LSTM with more layers
        model = Sequential([
            Bidirectional(LSTM(units=128, return_sequences=True), input_shape=input_shape),
            BatchNormalization(),
            Dropout(0.3),
            
            Bidirectional(LSTM(units=64, return_sequences=True)),
            BatchNormalization(),
            Dropout(0.3),
            
            Bidirectional(LSTM(units=32, return_sequences=False)),
            BatchNormalization(),
            Dropout(0.3),
            
            Dense(units=64, activation='relu'),
            BatchNormalization(),
            Dropout(0.2),
            
            Dense(units=32, activation='relu'),
            Dense(units=1)
        ])
    elif model_type == 'simple':
        # Simpler model for faster training
        model = Sequential([
            LSTM(units=64, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            LSTM(units=32, return_sequences=False),
            Dropout(0.2),
            Dense(units=16, activation='relu'),
            Dense(units=1)
        ])
    else:
        # Original basic model
        model = Sequential([
            LSTM(units=50, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            LSTM(units=50, return_sequences=True),
            Dropout(0.2),
            LSTM(units=50),
            Dropout(0.2),
            Dense(units=1)
        ])
    
    optimizer = Adam(learning_rate=LEARNING_RATE)
    model.compile(optimizer=optimizer, loss='huber', metrics=['mae'])
    return model

def train_model(model, X_train, y_train, X_test, y_test, progress_bar_placeholder=None, epochs=None):
    """Trains the LSTM model with early stopping and learning rate scheduling."""
    
    if epochs is None:
        epochs = EPOCHS
    
    # Callbacks for better training
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True,
        verbose=0
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        verbose=0
    )
    
    # Progress callback for Streamlit
    class ProgressCallback(tf.keras.callbacks.Callback):
        def __init__(self, total_epochs, placeholder):
            super().__init__()
            self.total_epochs = total_epochs
            self.placeholder = placeholder
            self.current_epoch = 0
            self.best_val_loss = float('inf')

        def on_epoch_end(self, epoch, logs=None):
            self.current_epoch += 1
            val_loss = logs.get('val_loss', 0)
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
            if self.placeholder:
                progress_percent = self.current_epoch / self.total_epochs
                self.placeholder.progress(
                    progress_percent, 
                    text=f"Epoch {self.current_epoch}/{self.total_epochs} | Val Loss: {val_loss:.6f} | Best: {self.best_val_loss:.6f}"
                )

    callbacks_list = [early_stopping, reduce_lr]
    if progress_bar_placeholder:
        callbacks_list.append(ProgressCallback(epochs, progress_bar_placeholder))

    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=BATCH_SIZE,
        validation_data=(X_test, y_test),
        verbose=0,
        callbacks=callbacks_list,
        shuffle=False  # Keep temporal order
    )
    return history

def make_predictions(model, X_test, scaler):
    """Makes predictions and inverse transforms them."""
    predicted_prices_scaled = model.predict(X_test, verbose=0)
    predicted_prices = scaler.inverse_transform(predicted_prices_scaled)
    return predicted_prices

def calculate_metrics(actual, predicted):
    """Calculates multiple evaluation metrics."""
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mae = mean_absolute_error(actual, predicted)
    mape = np.mean(np.abs((actual - predicted) / actual)) * 100
    r2 = r2_score(actual, predicted)
    
    # Direction accuracy
    actual_direction = np.diff(actual.flatten()) > 0
    predicted_direction = np.diff(predicted.flatten()) > 0
    direction_accuracy = np.mean(actual_direction == predicted_direction) * 100
    
    return {
        'rmse': rmse,
        'mae': mae,
        'mape': mape,
        'r2': r2,
        'direction_accuracy': direction_accuracy
    }

def calculate_rmse(actual, predicted):
    """Calculates Root Mean Squared Error (backward compatibility)."""
    return np.sqrt(np.mean((predicted - actual)**2))

# --- Interactive Plotly Charts ---
def plot_candlestick(data, ticker):
    """Creates an interactive candlestick chart with volume."""
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.7, 0.3],
        subplot_titles=(f'{ticker} Price', 'Volume')
    )
    
    # Candlestick
    fig.add_trace(
        go.Candlestick(
            x=data.index,
            open=data['Open'],
            high=data['High'],
            low=data['Low'],
            close=data['Close'],
            name='OHLC',
            increasing_line_color='#26a69a',
            decreasing_line_color='#ef5350'
        ),
        row=1, col=1
    )
    
    # Add moving averages if available
    if 'SMA_20' in data.columns:
        fig.add_trace(
            go.Scatter(x=data.index, y=data['SMA_20'], name='SMA 20', 
                      line=dict(color='orange', width=1)),
            row=1, col=1
        )
    if 'SMA_50' in data.columns:
        fig.add_trace(
            go.Scatter(x=data.index, y=data['SMA_50'], name='SMA 50',
                      line=dict(color='purple', width=1)),
            row=1, col=1
        )
    
    # Volume bars
    colors = ['#26a69a' if close >= open else '#ef5350' 
              for close, open in zip(data['Close'], data['Open'])]
    fig.add_trace(
        go.Bar(x=data.index, y=data['Volume'], name='Volume', marker_color=colors),
        row=2, col=1
    )
    
    fig.update_layout(
        title=f'{ticker} Stock Analysis',
        xaxis_rangeslider_visible=False,
        template='plotly_dark',
        height=600,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='rgba(128,128,128,0.2)')
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='rgba(128,128,128,0.2)')
    
    return fig

def plot_predictions_interactive(actual_prices, predicted_prices, ticker, dates=None):
    """Creates an interactive prediction chart with Plotly."""
    fig = go.Figure()
    
    x_axis = dates if dates is not None else list(range(len(actual_prices)))
    
    # Actual prices
    fig.add_trace(go.Scatter(
        x=x_axis,
        y=actual_prices.flatten(),
        mode='lines',
        name='Actual Price',
        line=dict(color='#2196F3', width=2)
    ))
    
    # Predicted prices
    fig.add_trace(go.Scatter(
        x=x_axis,
        y=predicted_prices.flatten(),
        mode='lines',
        name='Predicted Price',
        line=dict(color='#FF5722', width=2, dash='dot')
    ))
    
    # Add confidence band (simple estimation)
    std = np.std(actual_prices - predicted_prices)
    upper = predicted_prices.flatten() + 1.96 * std
    lower = predicted_prices.flatten() - 1.96 * std
    
    fig.add_trace(go.Scatter(
        x=x_axis,
        y=upper,
        mode='lines',
        name='95% CI Upper',
        line=dict(width=0),
        showlegend=False
    ))
    
    fig.add_trace(go.Scatter(
        x=x_axis,
        y=lower,
        mode='lines',
        name='95% Confidence Interval',
        line=dict(width=0),
        fill='tonexty',
        fillcolor='rgba(255, 87, 34, 0.2)'
    ))
    
    fig.update_layout(
        title=f'{ticker} Stock Price Prediction',
        xaxis_title='Time (Days in Test Set)',
        yaxis_title='Stock Price (USD)',
        template='plotly_dark',
        height=500,
        hovermode='x unified',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    return fig

def plot_predictions(actual_prices, predicted_prices, ticker):
    """Plots actual vs. predicted prices (matplotlib version for backward compatibility)."""
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.plot(actual_prices, color='#2196F3', label='Actual Stock Price', linewidth=2)
    ax.plot(predicted_prices, color='#FF5722', linestyle='--', label='Predicted Stock Price', linewidth=2)
    ax.fill_between(range(len(actual_prices)), 
                    actual_prices.flatten(), 
                    predicted_prices.flatten(), 
                    alpha=0.3, color='gray')
    ax.set_title(f'{ticker} Stock Price Prediction', fontsize=14, fontweight='bold')
    ax.set_xlabel('Time (Days in Test Set)')
    ax.set_ylabel('Stock Price (USD)')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig

def plot_loss_interactive(history):
    """Creates an interactive training history chart."""
    fig = go.Figure()
    
    epochs = list(range(1, len(history.history['loss']) + 1))
    
    fig.add_trace(go.Scatter(
        x=epochs,
        y=history.history['loss'],
        mode='lines+markers',
        name='Training Loss',
        line=dict(color='#4CAF50', width=2)
    ))
    
    fig.add_trace(go.Scatter(
        x=epochs,
        y=history.history['val_loss'],
        mode='lines+markers',
        name='Validation Loss',
        line=dict(color='#F44336', width=2)
    ))
    
    fig.update_layout(
        title='Model Training History',
        xaxis_title='Epoch',
        yaxis_title='Loss',
        template='plotly_dark',
        height=400,
        hovermode='x unified'
    )
    
    return fig

def plot_loss(history):
    """Plots training and validation loss (matplotlib version for backward compatibility)."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(history.history['loss'], label='Training Loss', color='#4CAF50', linewidth=2)
    ax.plot(history.history['val_loss'], label='Validation Loss', color='#F44336', linewidth=2)
    ax.set_title('Model Loss During Training', fontsize=14, fontweight='bold')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig

def plot_technical_indicators(data, ticker):
    """Creates a chart with technical indicators."""
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.5, 0.25, 0.25],
        subplot_titles=('Price with Bollinger Bands', 'RSI', 'MACD')
    )
    
    # Price with Bollinger Bands
    fig.add_trace(go.Scatter(x=data.index, y=data['Close'], name='Close', 
                            line=dict(color='#2196F3')), row=1, col=1)
    if 'BB_Upper' in data.columns:
        fig.add_trace(go.Scatter(x=data.index, y=data['BB_Upper'], name='BB Upper',
                                line=dict(color='gray', dash='dash')), row=1, col=1)
        fig.add_trace(go.Scatter(x=data.index, y=data['BB_Lower'], name='BB Lower',
                                line=dict(color='gray', dash='dash'),
                                fill='tonexty', fillcolor='rgba(128,128,128,0.2)'), row=1, col=1)
    
    # RSI
    if 'RSI' in data.columns:
        fig.add_trace(go.Scatter(x=data.index, y=data['RSI'], name='RSI',
                                line=dict(color='purple')), row=2, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)
    
    # MACD
    if 'MACD' in data.columns:
        fig.add_trace(go.Scatter(x=data.index, y=data['MACD'], name='MACD',
                                line=dict(color='blue')), row=3, col=1)
        fig.add_trace(go.Scatter(x=data.index, y=data['MACD_Signal'], name='Signal',
                                line=dict(color='orange')), row=3, col=1)
        colors = ['green' if val >= 0 else 'red' for val in data['MACD_Hist']]
        fig.add_trace(go.Bar(x=data.index, y=data['MACD_Hist'], name='Histogram',
                            marker_color=colors), row=3, col=1)
    
    fig.update_layout(
        title=f'{ticker} Technical Analysis',
        template='plotly_dark',
        height=700,
        showlegend=True
    )
    
    return fig

def predict_next_day(model, full_scaled_data, scaler, n_features=1):
    """Predicts the next day's price (highly speculative)."""
    if n_features == 1:
        last_sequence_scaled = full_scaled_data[-SEQUENCE_LENGTH:]
        last_sequence_scaled = np.reshape(last_sequence_scaled, (1, SEQUENCE_LENGTH, 1))
    else:
        last_sequence_scaled = full_scaled_data[-SEQUENCE_LENGTH:]
        last_sequence_scaled = np.reshape(last_sequence_scaled, (1, SEQUENCE_LENGTH, n_features))
    
    next_day_prediction_scaled = model.predict(last_sequence_scaled, verbose=0)
    next_day_prediction = scaler.inverse_transform(next_day_prediction_scaled)
    return next_day_prediction[0, 0]

def predict_next_n_days(model, full_scaled_data, scaler, n_days=5, n_features=1):
    """Predicts the next N days' prices (highly speculative)."""
    predictions = []
    current_sequence = full_scaled_data[-SEQUENCE_LENGTH:].copy()
    
    for _ in range(n_days):
        if n_features == 1:
            seq = np.reshape(current_sequence, (1, SEQUENCE_LENGTH, 1))
        else:
            seq = np.reshape(current_sequence, (1, SEQUENCE_LENGTH, n_features))
        
        next_pred_scaled = model.predict(seq, verbose=0)
        next_pred = scaler.inverse_transform(next_pred_scaled)[0, 0]
        predictions.append(next_pred)
        
        # Update sequence (simplified: only update first feature which is Close)
        new_row = current_sequence[-1].copy()
        if n_features == 1:
            new_row = next_pred_scaled[0, 0]
            current_sequence = np.append(current_sequence[1:], [[new_row]], axis=0)
        else:
            new_row[0] = next_pred_scaled[0, 0]
            current_sequence = np.append(current_sequence[1:], [new_row], axis=0)
    
    return predictions