# UncelimAll CrunchDAO & Numerai Quant ML Bot

Zero-capital weekly cross-sectional quantitative ML pipeline:
- Purged Time-Series K-Fold Cross-Validation (embargo=6 days, zero lookahead leakage)
- Ensemble (`Ridge` + `HistGradientBoostingRegressor`)
- Linear Feature Neutralization (orthogonalized signal for drawdown control)
- Automated weekly GitHub Actions verification & submission scaffold (`CRUNCH_API_KEY` secret ready).
