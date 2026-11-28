# ZAR/USD International Parity Dashboard (IFM CIA 1A)

Streamlit dashboard testing relative PPP, interest rate parity / carry trade and the International Fisher Effect for the South African Rand per US Dollar, monthly, Jan 2000 to Jan 2025. Data: FRED (EXSFUS, ZAFCPIALLMINMEI, CPIAUCSL, INTGSTZAM193N, TB3MS).

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Deploy (free public link)
1. Push this folder to a public GitHub repository.
2. Go to https://share.streamlit.io, sign in with GitHub, click "Create app".
3. Choose the repo, branch `main`, main file `app.py`, click Deploy.

## Theme file (.streamlit/config.toml)
    [theme]
    base = "dark"
    primaryColor = "#e84908"
    backgroundColor = "#0b0d12"
    secondaryBackgroundColor = "#161a23"
    textColor = "#e6e8ee"
