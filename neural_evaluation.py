from pathlib import Path

import numpy as np
import torch

from model import ReversiValueNetwork


torch.set_num_threads(1)

BASE_DIR = Path(__file__).resolve().parent


class NeuralEvaluator:

    def __init__(self, version="v2"):

        checkpoint = (
            BASE_DIR / "checkpoints"
            / f"reversi_model_{version}.pt"
        )

        self.model = ReversiValueNetwork()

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