GARCH Model Notebook

This repository contains a Jupyter notebook `GARCH.ipynb` that downloads S&P500 data with `yfinance`, computes log-returns and implements a simple GARCH(1,1) model (normal innovations). The goal is to learn how to compute conditional variance, estimate GARCH parameters by maximizing the log-likelihood, and produce short-term volatility forecasts.

What is included
- `GARCH.ipynb` : notebook implementing
  - data download (Yahoo / `yfinance`), preprocessing and log-return calculation
  - GARCH(1,1) variance recursion and log-likelihood (normal)
  - parameter estimation using `fmin_slsqp` (current implementation)
  - plotting of returns and estimated conditional volatility
  - train/test split and simple out-of-sample volatility prediction example

How to run
1. Install dependencies (example):

```
pip install yfinance pandas numpy matplotlib scipy
```

2. Open the notebook `GARCH.ipynb` and run cells in order. The notebook downloads daily S&P500 prices, computes log-returns and fits a GARCH(1,1) model.


Key files and variables
- `logret_df` : pandas Series of log-returns (decimal) with datetime index.
- `logret_array` : 1D numpy array used for estimation (in the notebook it is scaled by 100 to get the returns in %).
- `calc_cond_variance(theta, dist, returns)` : computes sigma_t^2 sequence for given parameters.
- `llgarch(theta, dist, returns)` : negative log-likelihood to minimize.

Current workflow implemented in the notebook
1. Download adjusted prices and compute `logret_df` and `logret_array`.
2. Define likelihood under normal residuals and compute conditional variance recursively.
3. Estimate parameters `(omega, alpha, beta)` with `fmin_slsqp` subject to alpha+beta<1.
4. Compute conditional volatility `sigma_t = sqrt(sigma_t^2)` and plot vs returns.
5. Split data into train/test, estimate on train, roll forward predicted volatility on the test set, and compare with realized volatility (|returns| or sqrt of squared returns over a window).

Notes and caveats
- For some tickers (e.g. indices) Yahoo may not provide an `Adj Close` column. Make sure `adj` is numeric before computing `np.log(adj)`.
- The current optimizer (`fmin_slsqp`) prints verbose output and can be fragile when constraints or array shapes are not handled exactly. Consider using `scipy.optimize.minimize` (SLSQP) or implementing your own optimizer with proper parameter transforms.
- Scaling matters: the notebook multiplies returns by 100 for estimation in one place — keep consistent units when interpreting omega/alpha/beta and when comparing with realized volatility.

Next steps (what I want to add)
1. Add more models to describe returns and volatility dynamics:
   - heavy-tailed innovations (Student-t) or mixture distributions
   - leverage/asymmetry models (GJR-GARCH, EGARCH)
   - consider realized-volatility informed models (HAR / realized-GARCH)

2. Implement the log-likelihood maximization manually (no `fmin_slsqp`):
   - derive and code the negative log-likelihood function with stable numerical safeguards
   - implement parameter transforms to enforce constraints (e.g. log for omega>0, softmax/normalization for alpha+beta<1)

3. Add robust diagnostics and validation:
   - standardized residuals (z_t = eps_t / sigma_t) checks (mean~0, var~1), ACF/PACF, Ljung-Box, ARCH-LM
   - QQ-plots against chosen innovation distribution
   - out-of-sample backtesting and rolling/window re-estimation

