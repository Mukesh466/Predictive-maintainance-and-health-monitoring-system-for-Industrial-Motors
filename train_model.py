import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

import joblib


# ============================================================
# 1. LOAD DATASET
# ============================================================

data = pd.read_csv("dataset.csv")

print("Dataset loaded successfully!")
print(data.head())
print("\nDataset shape:", data.shape)


# ============================================================
# 2. SELECT SENSOR FEATURES
# ============================================================

features = [
    "temperature",
    "vibration",
    "rpm",
    "load"
]

target = "health_score"


X = data[features]
y = data[target]


# ============================================================
# 3. HANDLE MISSING VALUES
# ============================================================

X = X.fillna(X.mean())
y = y.fillna(y.mean())


# ============================================================
# 4. NORMALIZE SENSOR DATA
# ============================================================

scaler = MinMaxScaler()

X_scaled = scaler.fit_transform(X)


# Save scaler for future prediction
joblib.dump(scaler, "scaler.pkl")

print("\nScaler saved as scaler.pkl")


# ============================================================
# 5. CREATE SEQUENCES FOR LSTM
# ============================================================

sequence_length = 10

X_sequences = []
y_sequences = []


for i in range(sequence_length, len(X_scaled)):

    X_sequences.append(
        X_scaled[i-sequence_length:i]
    )

    y_sequences.append(
        y.iloc[i]
    )


X_sequences = np.array(X_sequences)
y_sequences = np.array(y_sequences)


print("\nSequence shape:", X_sequences.shape)
print("Target shape:", y_sequences.shape)


# ============================================================
# 6. TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X_sequences,
    y_sequences,
    test_size=0.2,
    random_state=42
)


print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ============================================================
# 7. BUILD LSTM MODEL
# ============================================================

model = Sequential()


# First LSTM layer
model.add(
    LSTM(
        64,
        return_sequences=True,
        input_shape=(
            X_train.shape[1],
            X_train.shape[2]
        )
    )
)


model.add(Dropout(0.2))


# Second LSTM layer
model.add(
    LSTM(
        32,
        return_sequences=False
    )
)


model.add(Dropout(0.2))


# Output layer
model.add(
    Dense(1)
)


# ============================================================
# 8. COMPILE MODEL
# ============================================================

model.compile(
    optimizer="adam",
    loss="mean_squared_error",
    metrics=["mae"]
)


model.summary()


# ============================================================
# 9. EARLY STOPPING
# ============================================================

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)


# ============================================================
# 10. TRAIN MODEL
# ============================================================

history = model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stopping],
    verbose=1
)


# ============================================================
# 11. SAVE TRAINED MODEL
# ============================================================

model.save("motor_health_lstm.keras")

print("\nModel saved as motor_health_lstm.keras")


# ============================================================
# 12. MAKE PREDICTIONS
# ============================================================

predictions = model.predict(X_test)


# Convert predictions into 1D array
predictions = predictions.flatten()


# ============================================================
# 13. MODEL EVALUATION
# ============================================================

mae = mean_absolute_error(
    y_test,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predictions
    )
)


print("\n==============================")
print("MODEL PERFORMANCE")
print("==============================")

print("MAE :", mae)
print("RMSE:", rmse)


# ============================================================
# 14. PLOT ACTUAL VS PREDICTED
# ============================================================

plt.figure(figsize=(12, 6))

plt.plot(
    y_test,
    label="Actual Health Score"
)

plt.plot(
    predictions,
    label="Predicted Health Score"
)

plt.xlabel("Sample")
plt.ylabel("Motor Health Score")

plt.title(
    "Industrial Motor Health Prediction"
)

plt.legend()

plt.grid()

plt.show()


# ============================================================
# 15. PLOT TRAINING LOSS
# ============================================================

plt.figure(figsize=(10, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.title(
    "LSTM Training and Validation Loss"
)

plt.legend()

plt.grid()

plt.show()


# ============================================================
# 16. MOTOR CONDITION CLASSIFICATION
# ============================================================

def motor_condition(health_score):

    if health_score >= 80:
        return "NORMAL"

    elif health_score >= 50:
        return "WARNING"

    else:
        return "CRITICAL"


print("\n==============================")
print("MOTOR CONDITION")
print("==============================")


for score in predictions[:10]:

    condition = motor_condition(score)

    print(
        f"Health Score: {score:.2f} --> {condition}"
    )
