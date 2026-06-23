# ParkIntel AI 2.0 — Final Police Traffic Prototype

ParkIntel AI 2.0 is a police-and-traffic command dashboard for illegal-parking hotspot intelligence, enforcement planning, and future critical-hotspot prediction.

## Must-do upgrades included

✅ **XGBoost model**  
Random Forest has been replaced by an XGBoost-based hotspot prediction backend.

✅ **SHAP explainability**  
The Prediction Lab generates SHAP feature-importance summaries so judges can see why the model predicts a hotspot.

✅ **H3 geospatial indexing**  
The ML backend converts latitude/longitude into H3 geospatial cells for road-area hotspot intelligence.

✅ **Repeat-offender scoring**  
The backend scores recurring illegal-parking behavior. If a true anonymized vehicle/offender ID exists, it uses that. If not, it uses a repeat-pattern proxy based on police station, location, vehicle type, and violation type.

## Accuracy statement

The 90%+ accuracy is for **future critical illegal-parking hotspot prediction**, using time-based validation.

It is **not** live traffic-congestion accuracy because the CSV does not contain live congestion ground-truth labels such as traffic speed, vehicle density, CCTV congestion labels, or officer-confirmed congestion level.

## How to run

```powershell
cd path\to\parkintel-ai-2-final-prototype
python -m venv venv
.\venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Or double-click:

```text
run_parkintel.bat
```

## Demo flow

Police Control Room → Hotspot Map → Hotspot Detection → Enforcement Dispatch → Prediction Lab → Explainability & H3 → Submission Brief

## Important for final demo

Open **Prediction Lab** and click **Retrain genuine model now**.  
This will generate:

- XGBoost validation accuracy
- Precision, recall, F1-score, ROC-AUC
- Confusion matrix
- SHAP explainability
- H3 hotspot prediction cells
- Repeat-offender / repeat-pattern scoring
- Top predicted future critical hotspots
