# Private Vercel college inference variant

The original project remains intact in the repo root. This variant uses the actual original Keras LSTM weights converted to NumPy arrays. It does not retrain in the cloud; the original laptop project remains the training environment. Data is fetched on demand from the official Upstox historical endpoint or uploaded by the account owner as a CSV. No synthetic prices are substituted, no raw broker data or credentials are committed, no server-side persistent history is used, and the web app requires a private password and expires at 2026-12-30 17:00 IST. Forecast dates are approximate weekdays. This is academic research only, not a validated trading system.

Run `python export_models.py /absolute/path/to/time-series-data` in the project's trusted Keras environment. This generates private_models (gitignored) and checks equivalence against TensorFlow. Deploy only this directory into a separate private Vercel project. Set DEMO_USERNAME (defaults to college), DEMO_PASSWORD_HASH (SHA256 of a high entropy temporary password) and optional UPSTOX_ACCESS_TOKEN as sensitive environment variables; never commit them. The original market-data CSVs are not required for cloud runtime. Do not share Upstox market data with third parties.

`python -m pytest -q` runs synthetic numerical and endpoint tests after generating the private model bundle.
