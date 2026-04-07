import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from src.models.sequence_builder import create_sequences
from src.data.load_data import load_turbofan_data
from src.data.preprocess import (
    add_rul,
    add_failure_within_horizon,
    add_temporal_features,
)


class LSTMClassifier(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        _, (hidden, _) = self.lstm(x)
        last_hidden = hidden[-1]
        logits = self.fc(last_hidden)
        return logits


def standardize_sequences(X_seq: np.ndarray):
    mean = X_seq.mean(axis=(0, 1), keepdims=True)
    std = X_seq.std(axis=(0, 1), keepdims=True)
    std = np.where(std == 0, 1, std)
    X_scaled = (X_seq - mean) / std
    return X_scaled, mean, std


def apply_sequence_standardization(X_seq: np.ndarray, mean: np.ndarray, std: np.ndarray):
    return (X_seq - mean) / std


def train_lstm_model(
    X_seq: np.ndarray,
    y_seq: np.ndarray,
    epochs: int = 10,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
):
    X_train, X_test, y_train, y_test = train_test_split(
        X_seq,
        y_seq,
        test_size=0.2,
        random_state=42,
        stratify=y_seq,
    )

    X_train, mean, std = standardize_sequences(X_train)
    X_test = apply_sequence_standardization(X_test, mean, std)

    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)

    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    input_size = X_train.shape[2]
    model = LSTMClassifier(input_size=input_size, hidden_size=64, num_layers=1)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            logits = model(batch_X)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch + 1}/{epochs} - Loss: {avg_loss:.4f}")

    model.eval()
    with torch.no_grad():
        test_logits = model(X_test_tensor)
        test_probs = torch.sigmoid(test_logits).squeeze().numpy()
        test_preds = (test_probs >= 0.5).astype(int)

    print("\n=== LSTM MODEL PERFORMANCE ===")
    print(classification_report(y_test, test_preds))

    artifacts = {
        "mean": mean,
        "std": std,
    }

    return model, artifacts


def predict_lstm_probabilities(model, X_seq: np.ndarray, mean: np.ndarray, std: np.ndarray):
    X_scaled = apply_sequence_standardization(X_seq, mean, std)
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)

    model.eval()
    with torch.no_grad():
        logits = model(X_tensor)
        probs = torch.sigmoid(logits).squeeze().numpy()

    probs = np.clip(probs, 0.001, 0.999)
    return probs


if __name__ == "__main__":
    df = load_turbofan_data("data/raw/train_FD001.txt")
    df = add_rul(df)
    df = add_failure_within_horizon(df, horizon=30)
    df = add_temporal_features(df, window=5)

    feature_cols = [
        col for col in df.columns
        if col.startswith("sensor_") or "roll" in col or "delta" in col
    ]

    X_seq, y_seq = create_sequences(
        df,
        feature_cols=feature_cols,
        target_col="failure_within_horizon",
        window_size=5,
    )

    model, artifacts = train_lstm_model(
        X_seq,
        y_seq,
        epochs=10,
        batch_size=64,
        learning_rate=1e-3,
    )

    probs = predict_lstm_probabilities(
        model,
        X_seq[:5],
        artifacts["mean"],
        artifacts["std"],
    )

    print("\nFirst 5 LSTM probabilities:")
    print(probs)