import numpy as np
import torch

from model import ReversiValueNetwork


# Load dataset
data = np.load("training_data/reversi_dataset.npz")

X = data["X"]
y = data["y"]
game_ids = data["game_ids"]


# Reproduce the validation split
np.random.seed(42)

unique_games = np.unique(game_ids)
np.random.shuffle(unique_games)

split = int(len(unique_games) * 0.80)

val_games = unique_games[split:]
val_mask = np.isin(game_ids, val_games)

X_val = torch.tensor(X[val_mask], dtype=torch.float32)
y_val = y[val_mask]


# Load trained model
model = ReversiValueNetwork()

model.load_state_dict(
    torch.load(
        "checkpoints/reversi_model.pt",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()


# Generate predictions
with torch.no_grad():
    predictions = model(X_val).squeeze(1).numpy()


# Baseline: always predict zero
baseline = np.zeros_like(y_val)

baseline_mse = np.mean((baseline - y_val) ** 2)
model_mse = np.mean((predictions - y_val) ** 2)

baseline_mae = np.mean(np.abs(baseline - y_val))
model_mae = np.mean(np.abs(predictions - y_val))

improvement = (
    (baseline_mse - model_mse) / baseline_mse
) * 100


print("Validation samples:", len(y_val))

print("\nBaseline Results")
print(f"MSE: {baseline_mse:.6f}")
print(f"Piece MAE: {baseline_mae * 64:.2f}")

print("\nNeural Network Results")
print(f"MSE: {model_mse:.6f}")
print(f"Piece MAE: {model_mae * 64:.2f}")

print(f"\nMSE Improvement: {improvement:.2f}%")