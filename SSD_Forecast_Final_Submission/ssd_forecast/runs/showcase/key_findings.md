# Key findings

* 1-day lead: best is Gradient boosting with 10.7% lower squared error than persistence (95% CI 7.3 to 13.1%, significant); damped persistence 2.5%.
* 3-day lead: best is LSTM with 14.1% lower squared error than persistence (95% CI 6.1 to 20.5%, significant); damped persistence 7.2%.
* 7-day lead: best is Gradient boosting with 11.8% lower squared error than persistence (95% CI 5.7 to 16.8%, significant); damped persistence 7.2%.
* Held-out regions (main split): LSTM keeps 18.4% skill at 7 days on blocks never used in training. Across five different held-out regions (notebook 09) gradient boosting is the only model beating persistence everywhere: 12.5 +/- 2.3% at 7 days, against 5.1 +/- 8.9% for the LSTM.
* Wilting onset at 7 days: ConvLSTM detects it best (F1 0.39, recall 0.42, precision 0.37); persistence cannot detect onset at all.
* Recovery after rain is the hard case (best F1 0.45): rainfall is not an input, which is the clearest next step.
* Spatial networks carry a drying bias in the Nov to Dec wetting season (ConvLSTM -0.0114 m3/m3), learned from a fitting period dominated by dry-down; this costs RMSE while helping onset detection.
