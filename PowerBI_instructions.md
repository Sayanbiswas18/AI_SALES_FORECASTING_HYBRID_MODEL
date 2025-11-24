
# Power BI Instructions — Using predictions for Dashboard

1. Open Power BI Desktop.
2. Get Data -> Text/CSV -> select `predictions_sample.csv` or `predictions_output.csv`.
3. Set data types:
   - date -> Date
   - predicted_sales -> Whole Number
   - product_id, store -> Text
4. Recommended visuals:
   - Line chart: date (X) vs predicted_sales (Y), filter by product/store
   - Area chart: actual vs predicted (if you also import historical sales)
   - Card/KPI: Total predicted sales (next 90 days)
   - Decomposition tree: which product/store contributes most
   - What-if parameter: slider for % promotion uplift, then create measure:
       AdjustedPred = SUM(predicted_sales) * (1 + [PromotionUplift])
5. Create slicers for store, product, category, and date range.
6. To show forecast confidence, import Prophet's yhat_lower/yhat_upper if available and use ribbon chart or area with two lines.

Tip: Export the historical dataset `ecom_stock_hybrid_dataset.csv` into the same Power BI model to compute actual vs predicted comparisons.
