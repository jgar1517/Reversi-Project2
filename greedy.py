import numpy as np
from reversi import reversi

def choose_move(board, turn, time_limit):
    game = reversi()
    game.board = board.copy()

    best_move = (-1, -1)
    most_flips = 0
    for x, y in game.legal_moves(turn):
        flips = game.step(x, y, turn, commit = False)
        if flips > most_flips:
            most_flips = flips
            best_move = (x, y)
    return best_move