import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import random
import os

from reversi import reversi
from ai.greedy import choose_move as greedy_move
from ai.AI_logicv2 import miniMax

def select_move(game, turn, strategy):
    legal_moves = game.legal_moves(turn)

    if not legal_moves:
        return None

    if strategy == "random":
        return random.choice(legal_moves)

    if strategy == "greedy":
        return greedy_move(game.board, turn, None)

    if strategy == "mixed":
        if random.random() < 0.20:
            return random.choice(legal_moves)

        return greedy_move(game.board, turn, None)

    if strategy == "minimax":

        # Random exploration for diverse games
        if random.random() < 0.25:
            return random.choice(legal_moves)

        agent = miniMax(turn, None)
        agent.maxDepth = 2

        return agent.chooseMove(game.board, turn)

    raise ValueError("Unknown strategy")


def play_game(white_strategy, black_strategy):
    game = reversi()

    turn = 1
    passes = 0
    history = []

    while passes < 2:

        strategy = (
            white_strategy if turn == 1
            else black_strategy
        )

        move = select_move(game, turn, strategy)

        if move is None:
            passes += 1
        else:
            passes = 0

            # Record board from current player's perspective
            board = game.board.copy() * turn
            history.append((board.flatten(), turn))

            x, y = move
            game.step(x, y, turn)

        turn = -turn

    # Calculate final piece differential
    white_count = np.sum(game.board == 1)
    black_count = np.sum(game.board == -1)

    differential = white_count - black_count

    boards = []
    labels = []

    for board, player in history:
        boards.append(board)

        # Normalize outcome to player's perspective
        label = (differential * player) / 64.0
        labels.append(label)

    return boards, labels


def generate_dataset(num_games):

    all_boards = []
    all_labels = []
    all_game_ids = []

    for i in range(num_games):

        probability = random.random()

        if probability < 0.20:
            white, black = "random", "random"

        elif probability < 0.50:
            white, black = "greedy", "random"

            if random.random() < 0.50:
                white, black = black, white

        else:
            white, black = "mixed", "mixed"

        boards, labels = play_game(white, black)

        all_boards.extend(boards)
        all_labels.extend(labels)
        all_game_ids.extend([i] * len(boards))

        if (i + 1) % 100 == 0:
            print(f"Completed {i + 1}/{num_games} games")

    X = np.array(all_boards, dtype=np.float32)
    y = np.array(all_labels, dtype=np.float32)
    game_ids = np.array(all_game_ids)

    os.makedirs("training_data", exist_ok=True)

    np.savez_compressed(
        "training_data/reversi_dataset.npz",
        X=X,
        y=y,
        game_ids=game_ids
    )

    print("\nDataset generation complete!")
    print("Board shape:", X.shape)
    print("Label shape:", y.shape)
    print("Minimum label:", y.min())
    print("Maximum label:", y.max())
    print("Mean label:", y.mean())

def generate_stronger_dataset(num_games):

    all_boards = []
    all_labels = []
    all_game_ids = []

    for i in range(num_games):

        # Alternate which color minimax plays
        if i % 2 == 0:
            white, black = "minimax", "greedy"
        else:
            white, black = "greedy", "minimax"

        boards, labels = play_game(white, black)

        all_boards.extend(boards)
        all_labels.extend(labels)
        all_game_ids.extend([5500 + i] * len(boards))

        print(f"Completed {i + 1}/{num_games} games")

    X = np.array(all_boards, dtype=np.float32)
    y = np.array(all_labels, dtype=np.float32)
    game_ids = np.array(all_game_ids)

    os.makedirs("training_data", exist_ok=True)

    np.savez_compressed(
        "training_data/reversi_improved.npz",
        X=X,
        y=y,
        game_ids=game_ids
    )

    print("\nStronger dataset generation complete!")
    print("Board shape:", X.shape)
    print("Label shape:", y.shape)
    print("Minimum label:", y.min())
    print("Maximum label:", y.max())
    print("Mean label:", y.mean())


if __name__ == "__main__":
    random.seed(44)
    np.random.seed(44)

    print("Starting improved minimax data generation...")
    generate_stronger_dataset(500)
