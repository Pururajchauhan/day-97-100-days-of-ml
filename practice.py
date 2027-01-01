"""
Day 97: Capstone: My ML Portfolio Plan
100 Days of Machine Learning - original practice code by Pururaj Chauhan.
Reference fork: https://github.com/Pururajchauhan/100-days-of-machine-learning
(original course material belongs to its original author; this code is my own)
"""

import numpy as np
import pandas as pd

rng = np.random.default_rng(97)
n = 120
df = pd.DataFrame({
    "tenure_months": rng.integers(1, 60, n),
    "monthly_charge": rng.normal(800, 250, n).round(0),
    "support_calls": rng.integers(0, 8, n),
})
risk = (df["support_calls"] * 0.35 + df["monthly_charge"] / 900
        - df["tenure_months"] / 40)
df["churn"] = (risk + rng.normal(0, 0.8, n) > 1.6).astype(int)

split = int(0.8 * n)
train, test = df.iloc[:split], df.iloc[split:]
baseline = train["churn"].mean()
# Simple rule model tuned on train only:
rule = lambda d: ((d["support_calls"] >= 4) & (d["tenure_months"] < 24)).astype(int)
acc = (rule(test) == test["churn"]).mean()

print("Topic: Capstone: My ML Portfolio Plan")
print("Churn rate:", round(df["churn"].mean(), 3))
print("Baseline (always majority) test accuracy:",
      round(max(baseline, 1 - baseline), 3))
print("Rule model test accuracy:", round(acc, 3))
print(df.groupby("churn").mean(numeric_only=True).round(1))
