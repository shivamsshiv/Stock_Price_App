# 📈 Stock Price Predictor

An advanced Streamlit application that uses **Bidirectional LSTM neural networks** with technical indicators to predict stock closing prices using historical data from Yahoo Finance.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.6+-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-red.svg)

## ✨ Features

### 🧠 Advanced ML Model
- **Bidirectional LSTM** layers for better pattern recognition
- **Early stopping** to prevent overfitting
- **Learning rate scheduling** for optimal convergence
- **Batch normalization** for stable training
- **Huber loss** for robust predictions
- Multiple architecture options (Advanced, Simple, Basic)

### 📊 Technical Indicators
- **RSI** (Relative Strength Index) - Momentum oscillator
- **MACD** - Moving Average Convergence Divergence
- **Bollinger Bands** - Volatility bands
- **SMA/EMA** - Simple and Exponential Moving Averages
- **Volume indicators** - Volume ratio analysis

### 🎨 Modern UI Design
- Gradient header with professional styling
- Interactive **Plotly charts** (candlestick, predictions, technical analysis)
- Tabbed interface for organized views
- Responsive metric cards
- Dark theme compatible

### 📈 Evaluation Metrics
- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)
- MAPE (Mean Absolute Percentage Error)
- R² Score
- Direction Accuracy

## 📁 Files

| File | Description |
|------|-------------|
| `app.py` | Streamlit UI, orchestration, and visualization |
| `stock_predictor_model.py` | LSTM model, data processing, technical indicators |
| `requirements.txt` | Python dependencies |

## 🚀 Quick Start

### Prerequisites
- Python 3.8+ (3.8–3.11 recommended)
- Windows, macOS, or Linux

### Installation (PowerShell)

1. **Create and activate a virtual environment:**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. **Install dependencies:**
```powershell
pip install -r requirements.txt
```

3. **Run the app:**
```powershell
streamlit run app.py
```

### Installation (macOS/Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## 🎯 Usage

1. **Select a stock** from the sidebar dropdown or enter a custom ticker
2. **Choose date range** for historical analysis
3. **Configure model settings:**
   - Model Architecture (Advanced/Simple/Basic)
   - Enable/disable technical indicators
   - Set training epochs (10-200)
   - Set forecast days (1-30)
4. **Click "Run Prediction"** to start analysis

## 🔧 Configuration

### Model Architectures

| Type | Description | Use Case |
|------|-------------|----------|
| **Advanced** | Bidirectional LSTM with BatchNorm | Best accuracy, slower |
| **Simple** | Standard LSTM, fewer layers | Good balance |
| **Basic** | Original architecture | Fast training |

### Technical Indicators Toggle
- **Enabled**: Uses 12 features (RSI, MACD, Bollinger, MAs, Volume, Price changes)
- **Disabled**: Uses only Close price (faster, less accurate)

## 📊 Output Tabs

1. **📈 Predictions** - Actual vs Predicted prices with confidence intervals
2. **📊 Stock Analysis** - Interactive candlestick chart with volume
3. **📉 Technical Indicators** - RSI, MACD, Bollinger Bands visualization
4. **🎯 Training** - Loss curves and training metrics

## ⚠️ Notes & Troubleshooting

- **Slow training?** Use "Simple" or "Basic" model, reduce epochs
- **Data errors?** Check ticker symbol, expand date range
- **TensorFlow GPU?** Install `tensorflow-gpu` with matching CUDA/cuDNN
- **Memory issues?** Reduce epochs or use smaller date range

## 📚 Data Source

- **Yahoo Finance** via `yfinance` library
- Real-time historical OHLCV data
- No API key required

## ⚠️ Disclaimer

This project is for **educational and demonstration purposes only**.

- Stock market prediction is highly complex and speculative
- Past performance is NOT indicative of future results
- **Do NOT use these predictions for real investment decisions**
- The developers are not responsible for any financial losses

## 📄 License

MIT License - Feel free to use and modify for learning purposes.
