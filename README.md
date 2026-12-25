# 🏠 Bangalore Real Estate Price Analyzer

**Price analysis and fair-price prediction for 10,000+ Bangalore property listings.** It explores what drives prices, estimates a fair price for any home, and flags under- and over-priced listings.

🔗 **Live app:** https://blr-realestatee.streamlit.app/

![app](docs/app.png)

---

## Problem
Home buyers in Bangalore have no easy way to tell whether an asking price is fair. Prices vary more than 5x between localities, and listing data is messy. This project cleans real listing data, finds the main price drivers, and builds a model that estimates a fair price with a likely range.

## Features
| Tab | What it does |
|---|---|
| **Market overview** | Price distribution, median price by BHK, ₹/sqft by area type and construction status |
| **Locality explorer** | Most expensive and most affordable localities; drill into any locality |
| **💰 Price predictor** | Enter locality, size, BHK, etc. → fair price + 80% range + **deal check** (good deal / fair / overpriced) + comparable listings |
| **🔎 Bargain finder** | Listings priced well below the model's estimate, filterable, with CSV export |
| **Model performance** | Cross-validated comparison of 4 models, actual vs predicted chart |

## Key findings
1. **Location is the biggest price driver.** Rajaji Nagar (~₹14,000/sqft) costs **5.5x** more per sqft than Chandapura (~₹2,550/sqft).
2. **4 BHK homes cost ~45% more per sqft** than 2 BHK (₹7,000 vs ₹4,840), because large homes concentrate in premium localities.
3. **No under-construction discount.** Ready-to-move and under-construction homes are priced almost the same per sqft (₹5,147 vs ₹5,238).
4. **A simple model beat complex ones.** A log-log Linear Regression (R² **0.86**) outperformed Random Forest (0.75) and Gradient Boosting (0.73).
5. **837 listings (8%)** are priced 25%+ below the model's fair estimate: potential bargains, or homes with issues the data doesn't capture.

## Data cleaning
Raw data: 13,320 listings, 9 columns ([Bengaluru House Price Data, Kaggle](https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data)).

| Step | Rows left |
|---|---|
| Raw listings | 13,320 |
| Drop missing location / size / bath | 13,246 |
| Parse sqft ranges ("1133 - 1384") and units (Sq. Meter, Acres, Yards…) | 13,246 |
| Remove < 300 sqft per bedroom | 12,498 |
| Remove bathrooms > bedrooms + 2 | 12,489 |
| Global sanity bounds (≤ 15,000 sqft, ≤ 10 BHK, ₹1,500–50,000/sqft) | 12,440 |
| Location-wise ₹/sqft outliers (outside mean ± 1 std) | **10,171** |

Localities with ≤ 10 listings are grouped as "Other" (1,300 → 242 localities).

## Modelling
- **Target:** log(price), because prices are right-skewed. **Features:** locality (one-hot), area type, sqft, log(sqft), BHK, bathrooms, balconies, ready-to-move.
- **Validation:** 5-fold cross-validation; metrics reported on the price scale.

| Model | R² | Mean abs. error | Mean % error |
|---|---|---|---|
| **Linear Regression (log-log)** | **0.859** | **₹15.8 L** | **17.2%** |
| Ridge Regression | 0.856 | ₹15.9 L | 17.3% |
| Random Forest | 0.748 | ₹17.4 L | 18.2% |
| Gradient Boosting | 0.730 | ₹17.7 L | 18.3% |

**Why Linear Regression wins:** with log price and log sqft, the model becomes *price ≈ locality premium × size^β*, which is how property is actually priced. Tree models can't extrapolate beyond the sizes they've seen.

**Price range:** the 80% range comes from the model's own cross-validated errors (10th–90th percentile). 81% of actual prices fall inside it.

## Tech stack
Python · pandas · scikit-learn · Plotly · Streamlit

## Run locally
```bash
git clone https://github.com/<you>/blr-realestate.git
cd blr-realestate
python3 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.clean        # raw → data/processed/houses_clean.csv
python -m src.model        # compare models → data/processed/model_metrics.json
python -m streamlit run app/streamlit_app.py
```

## Project structure
```
├── data/raw/bengaluru_house_prices.csv     # original dataset
├── data/processed/                         # cleaned data + model metrics
├── src/clean.py                            # cleaning pipeline
├── src/model.py                            # model comparison, training, prediction
├── notebooks/eda.ipynb                     # exploratory analysis
└── app/streamlit_app.py                    # Streamlit app
```

## Limitations and next steps
- Listings are from around 2017–18 and are **asking** prices, not sale prices. With current data (e.g. scraped from 99acres or MagicBricks) the same pipeline would give current estimates.
- No property-level details (floor, age, amenities, exact coordinates). Adding geolocation would allow distance-to-metro and distance-to-IT-park features.
- Next: a map view, time trends with newer data, and SHAP explanations per prediction.

*For learning and analysis only. Not financial or investment advice.*
