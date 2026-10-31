"""
src package - core pipeline modules for the stock forecasting project.

Modules (in pipeline order):
    data_collection     - download raw OHLCV data from Yahoo Finance
    preprocessing       - clean data, build Prophet-format (ds, y) datasets
    exploratory_analysis- EDA charts and descriptive statistics
    forecasting         - train Prophet and generate future forecasts
    evaluation          - MAE / RMSE / MAPE + naive baseline comparison
    utils               - shared helpers (paths, validation, JSON I/O)
"""
