import torch
import torch.nn as nn


class ReversiValueNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh()
        )

    def forward(self, x):
        return self.network(x)


if __name__ == "__main__":
    model = ReversiValueNetwork()

    parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print(model)
    print("Trainable parameters:", parameters)

    board = torch.zeros(1, 64)
    output = model(board)

    print("Sample prediction:", output.item())