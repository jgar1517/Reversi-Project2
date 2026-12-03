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


class ReversiValueNetworkV4(nn.Module):
    """Larger FP32 value MLP; 57,857 parameters, with no policy/actor head."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(64, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1), nn.Tanh(),
        )

    def forward(self, x):
        return self.network(x)

    @torch.no_grad()
    def initialize_from_v3(self, state):
        """Embed V3 exactly while leaving extra units available for learning."""
        self.network[0].weight[:128].copy_(state['network.0.weight'])
        self.network[0].bias[:128].copy_(state['network.0.bias'])
        self.network[2].weight[:64, :128].copy_(state['network.2.weight'])
        self.network[2].weight[:64, 128:].zero_()
        self.network[2].bias[:64].copy_(state['network.2.bias'])
        self.network[4].weight.zero_()
        self.network[4].weight[:, :64].copy_(torch.eye(64))
        self.network[4].bias.zero_()
        self.network[6].weight.copy_(state['network.4.weight'])
        self.network[6].bias.copy_(state['network.4.bias'])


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
