# Nowcasting UK Unemployment with Google Trends

Code and data for my MSc Economics, Econometrics and Big Data dissertation at the University of Surrey (2025).

The project tests whether Google Trends search data improves nowcasts and forecasts of the UK unemployment rate between January 2004 and March 2025. It combines a rolling-window design with Lasso and Elastic Net for variable selection, followed by OLS on the selected variables. This shows which search terms matter, and when. A random forest is included as a check on the linear models.

## Key findings

- Search terms split into stable predictors and event-driven ones, such as "Brexit" and "Furlough", whose importance shifts between economic regimes.
- The best linear model (Full model with Elastic Net) cut one-month-ahead RMSE by 2.6% against an AR(3) benchmark, but Diebold-Mariano tests found no significant gain at any horizon.
- A random forest using the top eight selected variables reduced RMSE from 0.1100 to 0.1028, a statistically significant improvement over the benchmark (DM test p = 0.034). This suggests the linear models were limited by their functional form rather than by the data.
- The search signal fades quickly: at a 12-month horizon, the simple autoregressive benchmark performs best.

![Model RMSE against forecast horizon](images/rmse_vs_horizon.png)

*Out-of-sample RMSE by model and forecast horizon.*

## Methods

- **Data:** 40 Google Trends series (search terms, topics and job websites), averaged over 10 scraping runs to reduce sampling noise, plus the claimant count, FTSE 100, retail sales and an economic policy uncertainty index.
- **Preprocessing:** seasonal adjustment, stationarity tests (ADF) and Engle-Granger cointegration tests.
- **Models:** an AR(3) benchmark, an AR model with Google Trends (AR+GT), and a Full model that also includes the traditional indicators. Variables are selected with Lasso or Elastic Net and then re-estimated by OLS.
- **Evaluation:** 48-month rolling windows with time-series cross-validation, forecast horizons of 1, 3, 6 and 12 months, RMSE, cumulative squared forecast error and Diebold-Mariano tests.

## Repository structure

```
Data/
  Automated GT Data 1-10/    Pre-scraped Google Trends data (10 runs)
  Traditional Indicators/    Claimant count, FTSE 100, retail sales, EPU index
  Unemployment/              UK unemployment rate (target variable)
Part1 - Scraping GT Data.py
Part2 - Averaging and Merging GT Data.py
Part3 - Seasonal Adjustment, Stationarity Analysis, and Creating Lags.py
Part4 - In Sample Analysis.py
Part5 - Out of Sample Analysis.py
Part6 - Random Forest Check.py
```

## Running the code

The code was written and tested with Python 3.12.7. Paths are set relative to each script, so you can run it from wherever you clone the repository.

1. Install the dependencies:

   ```
   pip install -r requirements.txt
   ```

2. Run the scripts in order:

   ```
   python "Part2 - Averaging and Merging GT Data.py"
   python "Part3 - Seasonal Adjustment, Stationarity Analysis, and Creating Lags.py"
   python "Part4 - In Sample Analysis.py"
   python "Part5 - Out of Sample Analysis.py"
   python "Part6 - Random Forest Check.py"
   ```

Part 1 is optional. The repository already contains 10 runs of scraped Google Trends data, so you only need it if you want fresh data. Google Trends rate-limits requests, so scraping can take a long time.

Part 2 builds `Data/Final Dataset/`, which the later scripts read from and write their results to:

- In-sample results: `Data/Final Dataset/in-sample/`
- Out-of-sample results: `Data/Final Dataset/out-of-sample/`
- Random forest results: `Data/Final Dataset/random_forest_analysis/`

Some charts use LaTeX for their labels, so a LaTeX installation (such as MiKTeX or TeX Live) is needed to produce them. Part 5 is the slowest step.

## Licence

Released under the MIT Licence. See [LICENSE](LICENSE).
