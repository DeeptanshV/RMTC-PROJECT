import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import joblib

# =========================
# LOAD CSV
# =========================
# CSV should contain:
# actual_power,predicted_power

df = pd.read_csv("predictions.csv")

actual = df["actual_value"]
predicted = df["predicted_value"]

# =========================
# METRICS
# =========================
mae = mean_absolute_error(actual, predicted)
rmse = np.sqrt(mean_squared_error(actual, predicted))
r2 = r2_score(actual, predicted)

print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R2   : {r2:.4f}")

# =========================
# GRAPH 1:
# ACTUAL vs PREDICTED
# =========================
plt.figure(figsize=(12, 6))

plt.plot(actual.values, label="Actual Power", marker='o')
plt.plot(predicted.values, label="Predicted Power", marker='x')

plt.title("Actual vs Predicted Solar Power")
plt.xlabel("Sample / Day")
plt.ylabel("Power Generation")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("actual vs predicted power.svg",bbox_inches='tight')
plt.show()
