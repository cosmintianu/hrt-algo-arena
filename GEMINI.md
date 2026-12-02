# Algo Arena

Predict how a simulated stock moves after its news.

Each session is a synthetic stock that trades for 100 bars, with fictional headlines. You see bars 0-49 and their headlines. Predict the return from the close of bar 49 to the close of bar 59, minus the average return across sessions.

The in-sample data has 10,000 sessions with all 100 bars and their returns. The out-of-sample data also has 10,000 sessions with bars 0-49 only: their returns are hidden, and your upload is scored against them.

## What you submit

A CSV file with the header `headline_id,pred` and one row for each out-of-sample session. `headline_id` is the session number and `pred` is your forecast. In the notebook, `sessions.write_submission(...)` writes `predictions.csv`, and Arcade takes it as your submission file: press Submit to send it.

## How you are scored

Your profit for each session is `pred * returns`, and each session counts as one day. Your score is the annualised Sharpe ratio of that profit: `sqrt(252) * mean(daily_pnl) / stddev(daily_pnl)`. Higher is better, and it can be below zero.

You have only 10 submissions (uploads). Use the in-sample backtest (`sessions.run_ins_backtest`) to decide what is worth submitting.

## The notebook

The notebook is available at https://colab.research.google.com/drive/1r-w0rWHt5SiQ_l3zrUfvj_uc3jSoTkZ6?usp=drive_link. You should make a copy of this notebook and it will automatically download the source-code in cell 1.

If you'd rather run your notebook locally, you can simply download this notebook, and the data here https://drive.google.com/drive/folders/1mYOtE9R-XtdcJ4cPVpQYAxiPLD1Dm4vX?usp=drive_link
