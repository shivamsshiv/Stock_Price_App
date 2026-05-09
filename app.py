import streamlit as st  # This should be one of the first imports
import datetime
import numpy as np
import pandas as pd
from stock_predictor_model import (
    load_data, preprocess_data, split_data,
    build_model, train_model, make_predictions,
    calculate_rmse, calculate_metrics, plot_predictions, plot_loss,
    predict_next_day, predict_next_n_days, SEQUENCE_LENGTH,
    add_technical_indicators, plot_candlestick, 
    plot_predictions_interactive, plot_loss_interactive,
    plot_technical_indicators
)

# --- Page Configuration - THIS MUST BE THE FIRST STREAMLIT COMMAND ---
st.set_page_config(
    page_title="Stock Price Predictor", 
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS for Modern Design ---
st.markdown("""
<style>
    /* Main container styling */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        color: white;
        text-align: center;
    }
    
    .main-header h1 {
        margin: 0;
        font-size: 2.5rem;
        font-weight: 700;
    }
    
    .main-header p {
        margin: 0.5rem 0 0 0;
        opacity: 0.9;
        font-size: 1.1rem;
    }
    
    /* Card styling */
    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        text-align: center;
        margin-bottom: 1rem;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        font-size: 1.1rem;
        font-weight: 600;
        border-radius: 25px;
        width: 100%;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
    
    /* Info boxes */
    .warning-box {
        background: #fff3e0;
        border-left: 4px solid #ff9800;
        padding: 1rem;
        border-radius: 0 8px 8px 0;
        margin: 1rem 0;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# --- Header ---
st.markdown("""
<div class="main-header">
    <h1>📈 Stock Price Predictor</h1>
    <p>AI-Powered Stock Analysis using Advanced LSTM Neural Networks</p>
</div>
""", unsafe_allow_html=True)

# --- Sidebar for Inputs ---
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    st.markdown("---")
    
    # Stock Selection
    st.markdown("#### 📊 Stock Selection")
    
    popular_stocks = {
        "Apple": "AAPL",
        "Microsoft": "MSFT", 
        "Google": "GOOGL",
        "Amazon": "AMZN",
        "Tesla": "TSLA",
        "NVIDIA": "NVDA",
        "Meta": "META",
        "Custom": "custom"
    }
    
    stock_choice = st.selectbox("Quick Select", options=list(popular_stocks.keys()), index=0)
    
    if stock_choice == "Custom":
        ticker = st.text_input("Enter Ticker Symbol", value="AAPL").upper()
    else:
        ticker = popular_stocks[stock_choice]
        st.info(f"Selected: **{ticker}**")
    
    st.markdown("---")
    
    # Date Range
    st.markdown("#### 📅 Date Range")
    default_start_date = datetime.date(2020, 1, 1)
    default_end_date = datetime.date.today() - datetime.timedelta(days=1)
    
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Start", value=default_start_date)
    with col2:
        end_date = st.date_input("End", value=default_end_date, max_value=datetime.date.today() - datetime.timedelta(days=1))
    
    st.markdown("---")
    
    # Model Settings
    st.markdown("#### 🧠 Model Settings")
    
    model_type = st.selectbox(
        "Model Architecture",
        options=["advanced", "simple", "basic"],
        index=0,
        help="Advanced: Bidirectional LSTM | Simple: Faster training | Basic: Original"
    )
    
    use_features = st.checkbox("Use Technical Indicators", value=True, 
                               help="Include RSI, MACD, Bollinger Bands as features")
    
    epochs = st.slider("Training Epochs", min_value=10, max_value=200, value=50, step=10)
    
    forecast_days = st.slider("Forecast Days", min_value=1, max_value=30, value=5)
    
    st.markdown("---")
    
    run_button = st.button("🚀 Run Prediction", use_container_width=True)
    
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; font-size: 0.8rem;">
        <p>Built with ❤️ using Streamlit & TensorFlow</p>
    </div>
    """, unsafe_allow_html=True)

# --- Main Area ---
if run_button:
    if not ticker:
        st.error("⚠️ Please enter a stock ticker.")
    elif start_date >= end_date:
        st.error("⚠️ Error: Start date must be before end date.")
    elif (end_date - start_date).days < SEQUENCE_LENGTH + 10:
        st.error(f"⚠️ Date range too short. Need at least {SEQUENCE_LENGTH + 10} days.")
    else:
        with st.status(f"🔄 Processing {ticker} data...", expanded=True) as status:
            try:
                # 1. Load Data
                st.write("💾 **Step 1/6:** Loading historical data...")
                data = load_data(ticker, start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d'))
                
                if data is None or data.empty:
                    st.error(f"❌ Could not load data for {ticker}.")
                    status.update(label="Data loading failed!", state="error", expanded=False)
                    st.stop()
                    
                if len(data) < SEQUENCE_LENGTH:
                    st.error(f"❌ Not enough data. Please select an earlier start date.")
                    status.update(label="Data loading failed!", state="error", expanded=False)
                    st.stop()

                st.success(f"✅ Loaded {len(data):,} days of data for {ticker}")
                
                # 2. Preprocess Data
                st.write("⚙️ **Step 2/6:** Preprocessing data...")
                X, y, scaler, full_scaled_data, n_features = preprocess_data(data, use_features=use_features)
                
                if len(X) == 0:
                    st.error("❌ Not enough data to create sequences.")
                    status.update(label="Preprocessing failed!", state="error", expanded=False)
                    st.stop()

                st.success(f"✅ Created {len(X):,} sequences with {n_features} features")

                # 3. Split Data
                st.write("📊 **Step 3/6:** Splitting into training/testing sets...")
                X_train, X_test, y_train, y_test = split_data(X, y)
                
                if X_train.shape[0] == 0 or X_test.shape[0] == 0:
                    st.error("❌ Not enough data for training and testing.")
                    status.update(label="Data splitting failed!", state="error", expanded=False)
                    st.stop()
                    
                st.success(f"✅ Training: {X_train.shape[0]:,} | Testing: {X_test.shape[0]:,} samples")

                # 4. Build Model
                st.write(f"🧠 **Step 4/6:** Building {model_type.upper()} LSTM model...")
                model = build_model(input_shape=(X_train.shape[1], n_features), model_type=model_type)
                st.success(f"✅ Model built with {model.count_params():,} parameters")

                # 5. Train Model
                st.write(f"💪 **Step 5/6:** Training model...")
                progress_bar = st.progress(0, text="Initializing training...")
                history = train_model(model, X_train, y_train, X_test, y_test, progress_bar, epochs=epochs)
                actual_epochs = len(history.history['loss'])
                progress_bar.progress(1.0, text=f"✅ Complete! ({actual_epochs} epochs)")
                st.success(f"✅ Training complete in {actual_epochs} epochs!")

                # 6. Make Predictions
                st.write("📈 **Step 6/6:** Generating predictions...")
                predicted_prices = make_predictions(model, X_test, scaler)
                actual_prices = scaler.inverse_transform(y_test.reshape(-1, 1))
                
                metrics = calculate_metrics(actual_prices, predicted_prices)
                future_predictions = predict_next_n_days(model, full_scaled_data, scaler, 
                                                         n_days=forecast_days, n_features=n_features)
                
                status.update(label="✅ Prediction complete!", state="complete", expanded=False)

                # --- Display Results ---
                st.markdown("---")
                
                # Metrics Row
                st.markdown("### 📊 Model Performance Metrics")
                col1, col2, col3, col4, col5 = st.columns(5)
                
                with col1:
                    st.metric(label="RMSE", value=f"${metrics['rmse']:.2f}")
                with col2:
                    st.metric(label="MAE", value=f"${metrics['mae']:.2f}")
                with col3:
                    st.metric(label="MAPE", value=f"{metrics['mape']:.2f}%")
                with col4:
                    st.metric(label="R² Score", value=f"{metrics['r2']:.4f}")
                with col5:
                    st.metric(label="Direction Acc.", value=f"{metrics['direction_accuracy']:.1f}%")
                
                st.markdown("---")
                
                # Future Predictions
                st.markdown("### 🔮 Future Price Predictions")
                
                last_actual_price = float(data['Close'].iloc[-1])
                last_date = data.index[-1]
                
                pred_cols = st.columns(min(forecast_days, 5))
                for i, (col, pred) in enumerate(zip(pred_cols, future_predictions[:5])):
                    change_pct = ((pred - last_actual_price) / last_actual_price) * 100
                    with col:
                        st.metric(label=f"Day {i+1}", value=f"${pred:.2f}", delta=f"{change_pct:+.2f}%")
                
                if forecast_days > 5:
                    with st.expander(f"📅 View all {forecast_days} days forecast"):
                        forecast_df = pd.DataFrame({
                            'Day': [f"Day {i+1}" for i in range(forecast_days)],
                            'Predicted Price': [f"${p:.2f}" for p in future_predictions],
                            'Change %': [f"{((p - last_actual_price) / last_actual_price * 100):+.2f}%" for p in future_predictions]
                        })
                        st.dataframe(forecast_df, use_container_width=True, hide_index=True)
                
                st.markdown("---")
                
                # Tabs for different views
                tab1, tab2, tab3, tab4 = st.tabs(["📈 Predictions", "📊 Stock Analysis", "📉 Technical Indicators", "🎯 Training"])
                
                with tab1:
                    st.markdown("#### Actual vs Predicted Prices")
                    fig_pred = plot_predictions_interactive(actual_prices, predicted_prices, ticker)
                    st.plotly_chart(fig_pred, use_container_width=True)
                
                with tab2:
                    st.markdown("#### Interactive Stock Chart")
                    data_with_indicators = add_technical_indicators(data)
                    fig_candle = plot_candlestick(data_with_indicators, ticker)
                    st.plotly_chart(fig_candle, use_container_width=True)
                
                with tab3:
                    st.markdown("#### Technical Analysis Indicators")
                    if use_features:
                        data_with_indicators = add_technical_indicators(data)
                        fig_tech = plot_technical_indicators(data_with_indicators, ticker)
                        st.plotly_chart(fig_tech, use_container_width=True)
                    else:
                        st.info("💡 Enable 'Use Technical Indicators' to see this analysis.")
                
                with tab4:
                    st.markdown("#### Model Training Progress")
                    fig_loss = plot_loss_interactive(history)
                    st.plotly_chart(fig_loss, use_container_width=True)
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Final Training Loss", f"{history.history['loss'][-1]:.6f}")
                    with col2:
                        st.metric("Final Validation Loss", f"{history.history['val_loss'][-1]:.6f}")
                
                # Disclaimer
                st.markdown("---")
                st.markdown("""
                <div class="warning-box">
                    <strong>⚠️ Disclaimer:</strong> This model is for <strong>educational purposes only</strong>. 
                    <strong>Do NOT use these predictions for real investment decisions.</strong>
                </div>
                """, unsafe_allow_html=True)

            except Exception as e:
                st.error(f"❌ An error occurred: {e}")
                status.update(label="Error during processing!", state="error", expanded=True)
                import traceback
                with st.expander("🔍 View Error Details"):
                    st.code(traceback.format_exc())

else:
    # Welcome screen
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ### 👋 Welcome to the Stock Price Predictor!
        
        This application uses **advanced LSTM neural networks** to analyze historical stock data 
        and predict future price movements. 
        
        #### 🚀 Getting Started
        1. **Select a stock** from the sidebar (or enter a custom ticker)
        2. **Choose your date range** for historical analysis
        3. **Configure model settings** (architecture, epochs, features)
        4. **Click "Run Prediction"** to start the analysis
        
        #### 🧠 Model Features
        """)
        
        feat_col1, feat_col2 = st.columns(2)
        with feat_col1:
            st.markdown("""
            - ✅ Bidirectional LSTM layers
            - ✅ Early stopping
            - ✅ Learning rate scheduling
            - ✅ Batch normalization
            """)
        with feat_col2:
            st.markdown("""
            - ✅ Technical indicators (RSI, MACD, Bollinger)
            - ✅ Multiple architecture options
            - ✅ Multi-day forecasting
            - ✅ Interactive Plotly charts
            """)
        
        st.markdown("---")
        st.markdown("#### 📊 How It Works")
        
        with st.expander("1️⃣ Data Loading"):
            st.write("Fetches historical OHLCV data from Yahoo Finance.")
        
        with st.expander("2️⃣ Feature Engineering"):
            st.write("Calculates RSI, MACD, Bollinger Bands, Moving Averages.")
        
        with st.expander("3️⃣ Model Training"):
            st.write(f"Uses sequences of {SEQUENCE_LENGTH} days to predict the next day's price.")
        
        with st.expander("4️⃣ Prediction & Evaluation"):
            st.write("Evaluates on test data using RMSE, MAE, MAPE, R² Score, Direction Accuracy.")
    
    with col2:
        st.markdown("### 📈 Quick Stats")
        
        st.markdown("""
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    padding: 1.5rem; border-radius: 10px; color: white; text-align: center; margin-bottom: 1rem;">
            <div style="font-size: 2rem; font-weight: 700;">LSTM</div>
            <div style="font-size: 0.9rem; opacity: 0.9;">Neural Network</div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div style="background: #f0f2f6; padding: 1rem; border-radius: 10px; margin-bottom: 0.5rem;">
            <strong>📅 Sequence Length:</strong> 60 days
        </div>
        <div style="background: #f0f2f6; padding: 1rem; border-radius: 10px; margin-bottom: 0.5rem;">
            <strong>🔢 Max Features:</strong> 12 indicators
        </div>
        <div style="background: #f0f2f6; padding: 1rem; border-radius: 10px; margin-bottom: 0.5rem;">
            <strong>🎯 Early Stopping:</strong> Enabled
        </div>
        <div style="background: #f0f2f6; padding: 1rem; border-radius: 10px;">
            <strong>📊 Charts:</strong> Interactive Plotly
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        st.markdown("""
        <div style="background: #fff3e0; border-left: 4px solid #ff9800; padding: 1rem; border-radius: 0 8px 8px 0;">
            <strong>⚠️ Disclaimer</strong><br>
            For educational purposes only. Not financial advice.
        </div>
        """, unsafe_allow_html=True)
