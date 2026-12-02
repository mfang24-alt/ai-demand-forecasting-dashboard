# AI Supply Chain Dashboard

This is a working Streamlit web app based on the original forecasting V2 code and actual saved model results. It is not hosted yet.

## Quickest way to run locally

1. Install Python 3.10+.
2. In this folder run `pip install -r requirements.txt`.
3. Run `streamlit run app.py`.
4. Your browser opens the dashboard. Explore the saved real experiment, or upload the original `Online Retail.xlsx` and click **Train & evaluate models** to rerun the ML pipeline.

## Deploy as a shareable URL

Upload all files in this folder to a GitHub repository. In Streamlit Community Cloud (share.streamlit.io), create a new app pointing to `app.py`. A public URL is generated after deployment. The original dataset is not bundled; upload it from the sidebar when needed.

## Recording

Show the model metrics and predictions, switch to the inventory simulator, then change On-hand inventory from 100,000 to 150,000 and show how Suggested order changes. For an actual live model-training demonstration, upload the original dataset and click **Train & evaluate models**.

## Methodology notes

Random Forest and Ridge are ML; the moving average is a baseline; the replenishment equation is rule-based. The test uses 10 held-out weeks, and prior-week values are observed. Aggregate sales are a demand proxy; inventory scenarios are hypothetical. No cost savings are measured.
