# Predictive Maintenance ML Project

Predicts industrial equipment failures using machine sensor data, then optimizes maintenance scheduling to minimize downtime costs.

## Run locally
pip install -r requirements.txt
streamlit run app/streamlit_app.py

## Run with Docker
docker compose up --build
Then open http://localhost:8501

## Results
- LightGBM ROC-AUC: ~0.96
- Cost savings vs reactive maintenance: ~60%
