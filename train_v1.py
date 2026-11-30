import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import TensorDataset, DataLoader
from model import ReversiValueNetwork


# Training configuration
EPOCHS = 50
BATCH_SIZE = 256
LEARNING_RATE = 0.001
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

device = torch.device("cpu")


# Load dataset
data = np.load("training_data/reversi_dataset.npz")

X = data["X"]
y = data["y"]
game_ids = data["game_ids"]


# Split dataset by game
unique_games = np.unique(game_ids)
np.random.shuffle(unique_games)

split = int(len(unique_games) * 0.80)

train_games = unique_games[:split]
val_games = unique_games[split:]

train_mask = np.isin(game_ids, train_games)
val_mask = np.isin(game_ids, val_games)


# Convert NumPy arrays to PyTorch tensors
X_train = torch.tensor(X[train_mask], dtype=torch.float32)
y_train = torch.tensor(
    y[train_mask], dtype=torch.float32
).unsqueeze(1)

X_val = torch.tensor(X[val_mask], dtype=torch.float32)
y_val = torch.tensor(
    y[val_mask], dtype=torch.float32
).unsqueeze(1)


# Create datasets
train_dataset = TensorDataset(X_train, y_train)
val_dataset = TensorDataset(X_val, y_val)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# Initialize neural network
model = ReversiValueNetwork().to(device)

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# Training history
train_losses = []
val_losses = []

best_val_loss = float("inf")
best_epoch = 0

os.makedirs("checkpoints", exist_ok=True)

print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))
print("Device:", device)
print("\nStarting training...\n")


# Training loop
for epoch in range(EPOCHS):

    model.train()
    train_loss = 0.0

    for boards, labels in train_loader:

        boards = boards.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        predictions = model(boards)
        loss = criterion(predictions, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item() * boards.size(0)

    train_loss /= len(train_dataset)


    # Validation loop
    model.eval()

    val_loss = 0.0
    val_mae = 0.0

    with torch.no_grad():

        for boards, labels in val_loader:

            boards = boards.to(device)
            labels = labels.to(device)

            predictions = model(boards)

            loss = criterion(predictions, labels)

            val_loss += loss.item() * boards.size(0)

            val_mae += torch.abs(
                predictions - labels
            ).sum().item()

    val_loss /= len(val_dataset)
    val_mae /= len(val_dataset)

    train_losses.append(train_loss)
    val_losses.append(val_loss)


    # Save best model
    if val_loss < best_val_loss:

        best_val_loss = val_loss
        best_epoch = epoch + 1

        torch.save(
            model.state_dict(),
            "checkpoints/reversi_model.pt"
        )

    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.6f} | "
        f"Val Loss: {val_loss:.6f} | "
        f"Val MAE: {val_mae:.6f} | "
        f"Piece MAE: {val_mae * 64:.2f}"
    )


print("\nTraining complete!")
print("Best epoch:", best_epoch)
print("Best validation loss:", best_val_loss)
print("Model saved to checkpoints/reversi_model.pt")


# Plot training history
plt.figure(figsize=(10, 5))

plt.plot(
    range(1, EPOCHS + 1),
    train_losses,
    label="Training Loss"
)

plt.plot(
    range(1, EPOCHS + 1),
    val_losses,
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Reversi Value Network Training")
plt.legend()
plt.grid(True)

plt.savefig(
    "checkpoints/training_loss.png",
    dpi=150
)

plt.show()
