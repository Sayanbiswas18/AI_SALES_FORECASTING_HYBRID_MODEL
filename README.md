
# E-commerce + Stock-style Sales Forecasting (Advanced Hybrid)

This package contains a ready-made project for a combined e-commerce and stock-influenced sales forecasting system using an advanced hybrid model (Prophet + LSTM).

## Files included
- ecom_stock_hybrid_dataset.csv : synthetic dataset (daily) for stores and products
- predictions_sample.csv        : sample future predictions (90 days)
- train_and_predict.py          : runnable script to train Prophet and LSTM and blend forecasts
- PowerBI_instructions.md       : how to import predictions into Power BI and build visuals
- Project_Report.md             : abstract, methodology, evaluation guidance
- README.md                     : this file

## How to use
1. Download the package and extract.
2. Inspect `ecom_stock_hybrid_dataset.csv`. It's daily-level synthetic sales data with features:
   date, store, product_id, category, price, rating, promotion, stock_index, sales
3. Run `train_and_predict.py` (recommended in a virtualenv with required packages).
   - Installs required: pandas,numpy,prophet,tensorflow,scikit-learn,matplotlib
4. After training, use `predictions_output.csv` (or `predictions_sample.csv`) and import into Power BI.
5. Follow `PowerBI_instructions.md` for dashboard guidance.

Good luck with your project! If you want, I can now:
- create a Power BI (.pbix) template (I cannot run Power BI here, but I can supply step-by-step visuals and JSON of visuals),
- expand the notebook to train per store+product,
- or create a presentation slide deck.

