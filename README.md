# SmartPack AI — Intelligent Food Packaging Material Recommendation System

A full-stack **Machine Learning + Packaging Science** decision-support application built with open datasets extracted from:
- **[whps0620/Food-Pack-Mapper](https://github.com/whps0620/Food-Pack-Mapper)** (Wageningen University & Research / CIRAD TRANSMAT permeability corpus)
- **[foodopendata/food-composition-ch](https://github.com/foodopendata/food-composition-ch)** (Swiss Food Composition Database `generic-foods.csv`)

## Key Features
- **975+ Searchable Food Commodities** with laboratory moisture %, fat %, FDA approximate pH ranges, and UC Davis postharvest respiration rates.
- **42 Packaging Materials** (35 cleaned `Food-Pack-Mapper` material profiles + 7 industry laminates & breathable films) with OTR, WVTR, thickness, sealability, grease resistance, cost tier, sustainability score, and end-of-life guidance.
- **Pure-NumPy Random Forest & Decision Tree** (`src/ml_forest.py`) trained on 7,182 food-material pairs with 5-fold group cross-validation.
- **Shelf-Life Estimator & MAP Gas Calculator**, **Interactive SVG Log-Log Permeability Safe-Zone Map**, **Side-by-Side Material Comparison**, **Printable/Exportable Spec Sheet**, and **Lab Feedback + Active Learning Retraining Loop**.

## Run Locally
```powershell
python src\extract_dataset.py
python src\train_model.py
python -m unittest discover -s tests -v
python -m uvicorn api:app --app-dir src --port 8080
```
Then open `http://127.0.0.1:8080` in your browser.
