"""AI_logicv2 minimax with a weighted neural score at nonterminal leaves."""

import math
import time

import numpy as np

from ai.AI_logicv2 import evaluation, miniMax
from reversi import reversi
from training.neural_evaluation import load_evaluator


MODEL_VERSION = "v4"
NEURAL_WEIGHT = 1.0


class HybridEvaluation(evaluation):
    def __init__(self, neural, weight):
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("Neural weight must be finite and nonnegative.")
        self.neural = neural
        self.weight = weight

    def combinedScore(self, board, me, turn):
        heuristic = super().combinedScore(board, me)
        if self.weight == 0:
            return heuristic
        # Training inputs/targets use the player to move. Convert to root view.
        neural_score = self.neural.evaluate(board, turn) * turn * me
        return heuristic + self.weight * neural_score


class HybridSearch(miniMax):
    """Retain V2 move ordering and alpha-beta, with safe leaves and timeouts."""

    def __init__(self, me, time_limit, evaluator):
        super().__init__(me, time_limit)
        self.evaluator = evaluator
        self.completed_depth = 0
        self.nodes = 0
        self.leaf_evaluations = 0

    def search(self, board, turn, depth, score, alpha, beta):
        if time.perf_counter() >= self.deadline:
            raise TimeoutError
        self.nodes += 1
        game = reversi()
        game.board = board
        moves = game.legal_moves(turn)

        # Resolve terminal positions and passes even at the search horizon.
        if not moves:
            if not game.legal_moves(-turn):
                return 1000 * self.evaluator.pieceScore(board, self.me)
            return self.search(board, -turn, max(0, depth - 1), score, alpha, beta)

        if depth == 0:
            self.leaf_evaluations += 1
            value = score(board, self.me, turn)
            if time.perf_counter() >= self.deadline:
                raise TimeoutError
            return value

        maximizing = turn == self.me
        best = float('-inf') if maximizing else float('inf')
        for x, y in self.orderMoves(moves):
            child = reversi()
            child.board = board.copy()
            child.step(x, y, turn)
            value = self.search(child.board, -turn, depth - 1, score, alpha, beta)
            if maximizing:
                best = max(best, value)
                alpha = max(alpha, best)
            else:
                best = min(best, value)
                beta = min(beta, best)
            if alpha >= beta:
                break
        return best

    def chooseMove(self, board, turn):
        game = reversi()
        game.board = board
        moves = game.legal_moves(turn)
        if not moves:
            return (-1, -1)

        # Preserve V2's immediate corner preference without repeated searches.
        for corner in ((0, 0), (0, 7), (7, 0), (7, 7)):
            if corner in moves:
                return corner

        best_move = moves[0]
        score = self.evaluator.combinedScore
        limit = min(self.maxDepth, int(np.count_nonzero(board == 0)))
        try:
            for depth in range(1, limit + 1):
                candidate = self.bestMove(board, turn, depth, score)
                if time.perf_counter() >= self.deadline:
                    raise TimeoutError
                best_move = candidate
                self.completed_depth = depth
        except TimeoutError:
            # Includes depth one: always retain a legal, completed result.
            pass
        return best_move


class HybridPlayer:
    def __init__(self, version=MODEL_VERSION, weight=NEURAL_WEIGHT):
        if version not in ("v1", "v2", "v3", "v4"):
            raise ValueError("Model version must be v1, v2, v3, or v4.")
        self.evaluator = HybridEvaluation(None, weight)
        if weight:
            self.evaluator.neural = load_evaluator(version)
        self.last_stats = {}

    def choose_move(self, board, turn, time_limit):
        started = time.perf_counter()
        search = HybridSearch(turn, time_limit, self.evaluator)
        move = search.chooseMove(board, turn)
        self.last_stats = {
            "completed_depth": search.completed_depth,
            "nodes": search.nodes,
            "leaf_evaluations": search.leaf_evaluations,
            "elapsed": time.perf_counter() - started,
        }
        return move


_player = HybridPlayer()


def choose_move(board, turn, time_limit):
    return _player.choose_move(board, turn, time_limit)
