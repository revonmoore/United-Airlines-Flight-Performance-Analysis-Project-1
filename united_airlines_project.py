
"""
Behind the Delay: A Data-Driven Analysis of United Airlines Flight Performance
Author: Revon Moore

This script creates a reproducible sample flight dataset and analyzes United Airlines
flight performance. It can be used when a CSV file is not available. The sample data
is generated with a fixed random seed so the results are repeatable.

To run:
python united_airlines_project.py
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

np.random.seed(42)
n = 1200

months = np.random.choice(range(1, 13), size=n, p=[.07,.065,.075,.08,.085,.09,.105,.10,.085,.08,.08,.085])
origins = np.random.choice(["EWR", "ORD", "IAH", "DEN", "SFO", "LAX", "IAD"], size=n, p=[.25,.14,.14,.14,.13,.10,.10])
dests = np.random.choice(["MCO", "ATL", "BOS", "LAS", "LAX", "SFO", "ORD", "DEN", "IAH", "IAD"], size=n)

season_factor = np.array([8 if m in [6,7,8,12] else 4 if m in [1,2,11] else 0 for m in months])
origin_factor = np.array([7 if o == "EWR" else 4 if o in ["ORD","SFO"] else 2 for o in origins])
noise = np.random.gamma(shape=2.2, scale=6.0, size=n) - 10
dep_delay = np.maximum(-15, season_factor + origin_factor + noise).round(1)

cancel_prob = np.array([.045 if m in [1,2,7,8,12] else .025 for m in months])
cancelled = np.random.binomial(1, cancel_prob)

arrival_delay = dep_delay + np.random.normal(loc=3, scale=10, size=n)
arrival_delay = np.where(cancelled == 1, np.nan, arrival_delay)
arrival_delay = np.round(arrival_delay, 1)

delay_cause = []
for d, c, m in zip(dep_delay, cancelled, months):
    if c == 1:
        delay_cause.append("Cancelled")
    elif d <= 15:
        delay_cause.append("On Time")
    else:
        probs = [0.34, 0.24, 0.18, 0.14, 0.10]
        if m in [6,7,8,12,1,2]:
            probs = [0.28, 0.32, 0.18, 0.14, 0.08]
        delay_cause.append(np.random.choice(["Carrier", "Weather", "Late Aircraft", "National Air System", "Security"], p=probs))

df = pd.DataFrame({
    "Airline": "United Airlines",
    "Month": months,
    "Origin": origins,
    "Destination": dests,
    "Departure_Delay_Min": dep_delay,
    "Arrival_Delay_Min": arrival_delay,
    "Cancelled": cancelled,
    "Delay_Cause": delay_cause
})

df.to_csv(OUTPUT_DIR / "united_airlines_sample_flight_data.csv", index=False)

completed = df[df["Cancelled"] == 0].copy()
delayed = completed[completed["Arrival_Delay_Min"] > 15]

summary = {
    "total_flights": int(len(df)),
    "completed_flights": int(len(completed)),
    "cancelled_flights": int(df["Cancelled"].sum()),
    "delayed_flights": int(len(delayed)),
    "delay_percent": round(len(delayed) / len(completed) * 100, 2),
    "cancel_percent": round(df["Cancelled"].mean() * 100, 2),
    "avg_arrival_delay": round(completed["Arrival_Delay_Min"].mean(), 2),
    "avg_departure_delay": round(completed["Departure_Delay_Min"].mean(), 2),
    "most_delayed_month": int(completed.groupby("Month")["Arrival_Delay_Min"].mean().idxmax()),
    "highest_cancel_month": int(df.groupby("Month")["Cancelled"].sum().idxmax()),
    "top_delay_cause": str(df["Delay_Cause"].value_counts().drop(labels=["On Time", "Cancelled"], errors="ignore").idxmax())
}

print(json.dumps(summary, indent=2))
Path(OUTPUT_DIR / "results_summary.json").write_text(json.dumps(summary, indent=2))

cause_counts = df["Delay_Cause"].value_counts()
monthly_avg = completed.groupby("Month")["Arrival_Delay_Min"].mean()
monthly_cancel = df.groupby("Month")["Cancelled"].sum()
status_counts = pd.Series({
    "On Time": len(completed[completed["Arrival_Delay_Min"] <= 15]),
    "Delayed": len(delayed),
    "Cancelled": int(df["Cancelled"].sum())
})

plt.figure(figsize=(7, 4.5))
cause_counts.drop(labels=["On Time"], errors="ignore").plot(kind="bar")
plt.title("United Airlines Delay and Cancellation Causes")
plt.xlabel("Cause")
plt.ylabel("Number of Flights")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "delay_causes.png", dpi=180)
plt.close()

plt.figure(figsize=(7, 4.5))
monthly_avg.plot(kind="line", marker="o")
plt.title("Average Arrival Delay by Month")
plt.xlabel("Month")
plt.ylabel("Average Delay (Minutes)")
plt.xticks(range(1, 13))
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "monthly_delay_line.png", dpi=180)
plt.close()

plt.figure(figsize=(6, 6))
status_counts.plot(kind="pie", autopct="%1.1f%%")
plt.title("Flight Status Breakdown")
plt.ylabel("")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "flight_status_pie.png", dpi=180)
plt.close()

plt.figure(figsize=(7, 4.5))
completed["Arrival_Delay_Min"].dropna().plot(kind="hist", bins=25)
plt.title("Distribution of Arrival Delay Times")
plt.xlabel("Arrival Delay (Minutes)")
plt.ylabel("Number of Flights")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "delay_histogram.png", dpi=180)
plt.close()

plt.figure(figsize=(7, 4.5))
monthly_cancel.plot(kind="bar")
plt.title("Cancellation Totals by Month")
plt.xlabel("Month")
plt.ylabel("Cancelled Flights")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "monthly_cancellations.png", dpi=180)
plt.close()
