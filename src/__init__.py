"""
src package - core pipeline modules for the stock forecasting project.

Modules (in pipeline order):
    upstox_client        - OAuth 2.0 flow + Upstox API V3 HTTP client
    data_collection      - download raw OHLCV candles from Upstox
    preprocessing        - clean data, chronological split, LSTM windows
    exploratory_analysis - EDA charts and descriptive statistics
    lstm_model           - build / train / persist the Keras LSTM
    evaluation           - MAE / RMSE / MAPE + naive baseline comparison
    opinion              - technical indicators -> BUY/SELL/HOLD verdict
    store                - SQLite persistence for completed analyses
    instruments          - searchable NSE instrument universe
    utils                - shared helpers (paths, validation, JSON I/O)
"""
