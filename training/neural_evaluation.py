from pathlib import Path
from functools import lru_cache
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from training.model import ReversiValueNetwork, ReversiValueNetworkV4


torch.set_num_threads(1)

BASE_DIR = Path(__file__).resolve().parent.parent


class NeuralEvaluator:

    def __init__(self, version="v2"):

        checkpoint = (
            BASE_DIR / "checkpoints"
            / f"reversi_model_{version}.pt"
        )

        self.model = ReversiValueNetworkV4() if version == "v4" else ReversiValueNetwork()

        self.model.load_state_dict(
            torch.load(
                checkpoint,
                map_location="cpu",
                weights_only=True
            )
        )

        self.model.eval()

    @torch.inference_mode()
    def evaluate(self, board, turn):

        # Convert board to current player's perspective
        board = np.asarray(board, dtype=np.float32)
        board = board * turn

        # Flatten board into 64 input features
        board_tensor = torch.from_numpy(
            board.reshape(1, 64)
        )

        prediction = self.model(board_tensor)

        # Convert normalized prediction to piece differential
        return prediction.item() * 64.0


@lru_cache(maxsize=4)
def load_evaluator(version):
    """Share each FP32 model between players and warm it before move timing."""
    neural = NeuralEvaluator(version)
    board = np.zeros((8, 8), dtype=np.float32)
    board[3, 3] = board[4, 4] = 1
    board[3, 4] = board[4, 3] = -1
    neural.evaluate(board, 1)
    return neural


if __name__ == "__main__":

    from reversi import reversi

    game = reversi()

    evaluator_v1 = NeuralEvaluator("v1")
    evaluator_v2 = NeuralEvaluator("v2")

    print("Starting board:")
    print(game.board)

    print("\nVersion 1 prediction:")
    print(evaluator_v1.evaluate(game.board, 1))

    print("\nVersion 2 prediction:")
    print(evaluator_v2.evaluate(game.board, 1))
