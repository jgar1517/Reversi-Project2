#Zijie Zhang, Sep.24/2023
#
#This is the only file you need to change. reversi_client.py calls choose_move() every time it is your turn.
import time
import numpy as np
from reversi import reversi


def choose_move(board, turn, time_limit):
    """Pick the square to play and return it as (x, y).

    board      : 8x8 numpy array. 1 = white piece, -1 = black piece, 0 = empty.
                 board[x, y] is row x, column y, exactly as print(board) and the game window show it.
    turn       : 1 if you are playing white, -1 if you are playing black.
    time_limit : seconds you have to answer, or None if there is no limit.
                 Answer late, or with an illegal move, and you forfeit this turn.

    You are only asked to move when you have at least one legal move.
    The reversi class helps you think:
        game.legal_moves(turn)                  -> list of (x, y) you may play
        game.step(x, y, turn, commit = False)   -> how many pieces that move flips, board untouched
        game.step(x, y, turn)                   -> actually play it (copy the board first when searching ahead)
    """
    return miniMax(turn, time_limit).chooseMove(board, turn)

    
class miniMax:
    def __init__(self, me, time_limit):
        self.me = me
        if time_limit is None:
            self.deadline = float('inf')
            self.maxDepth = 4
        else:
            self.deadline = time.perf_counter() + 0.8 * time_limit
            self.maxDepth = 60

    def orderMoves(self, moves):
        def move_priority(move):
            x, y = move
            return evaluation().weights[x, y]

        return sorted(moves, key=move_priority, reverse=True)


    def search(self, board, turn, depth, score, alpha, beta):
        if time.perf_counter() > self.deadline:
            raise TimeoutError
        if depth == 0:
            return score(board, self.me)
        game = reversi()
        game.board = board
        moves = self.orderMoves(game.legal_moves(turn))

        if len(moves) == 0:
            if len(game.legal_moves(-turn)) == 0:
                return 1000 * evaluation().pieceScore(board, self.me)
            return self.search(board, -turn, depth-1, score, alpha, beta)
        
        if turn == self.me:
            best = float('-inf')
            for x, y in moves:
                child = reversi()
                child.board = board.copy()
                child.step(x, y, turn)
                value = self.search(child.board, -turn, depth-1, score, alpha, beta)
                best = max(best, value)
                alpha = max(alpha, best)
                if alpha >= beta:
                    break
            return best

        best = float('inf')
        for x, y in moves:
            child = reversi()
            child.board = board.copy()
            child.step(x, y, turn)
            value = self.search(child.board, -turn, depth-1, score, alpha, beta)
            best = min(best, value)
            beta = min(beta, best)
            if alpha >= beta:
                break
        return best
    
    def bestMove(self, board, turn, depth, score):
        game = reversi()
        game.board = board

        moves = game.legal_moves(turn)

        corners = [(0, 0), (0, 7), (7, 0), (7, 7)]
        for corner in corners:
            if corner in moves:
                return corner

        best_move = (-1, -1)
        best_value = float('-inf')

        for x, y in self.orderMoves(moves):
            child = reversi()
            child.board = board.copy()
            child.step(x, y, turn)
            value = self.search(
                child.board, -turn, depth-1,
                score, best_value, float('inf')
            )

            if value > best_value:
                best_value = value
                best_move = (x, y)

        return best_move



    
    def chooseMove(self, board, turn):
        score = evaluation().chooseScoringFunction(board)
        emptySquares = np.count_nonzero(board == 0)

        best_move = self.bestMove(board, turn, 1, score)
        depth = 2
        try:
            while depth <= min(self.maxDepth, emptySquares):
                best_move = self.bestMove(board, turn, depth, score)
                depth += 1
        except TimeoutError:
            pass
        return best_move

class evaluation:
        #add conditionals based on current state of game / if we can guess what opponent is using
    def chooseScoringFunction(self, board):
        # Use a dynamic evaluator so each searched board is scored
        # according to its current game phase.
        return self.combinedScore
    
    def combinedScore(self, board, me):
        # Determine the game phase using the number of empty squares.
        empty_squares = np.count_nonzero(board == 0)

        if empty_squares > 44:
            return self.openingScore(board, me)
        elif empty_squares > 16:
            return self.midgameScore(board, me)
        else:
            return self.endgameScore(board, me)

    def pieceScore(self, board, me):
        return np.count_nonzero(board == me) - np.count_nonzero(board == -me)
    # Positional weights favor corners and edges while penalizing
    # risky squares adjacent to corners.
    weights = np.array([
        [100, -20,  10,   5,   5,  10, -20, 100],
        [-20, -50,  -2,  -2,  -2,  -2, -50, -20],
        [ 10,  -2,   1,   1,   1,   1,  -2,  10],
        [  5,  -2,   1,   0,   0,   1,  -2,   5],
        [  5,  -2,   1,   0,   0,   1,  -2,   5],
        [ 10,  -2,   1,   1,   1,   1,  -2,  10],
        [-20, -50,  -2,  -2,  -2,  -2, -50, -20],
        [100, -20,  10,   5,   5,  10, -20, 100],
    ])
    # Score corner ownership separately because corners are permanently stable
    # and have a large strategic impact beyond their positional weight.
    def cornerScore(self, board, me):
        corners = [board[0, 0], board[0, 7], board[7, 0], board[7, 7]]
        return corners.count(me) - corners.count(-me)
    
    #potential mobility 
    def potentialMobilityScore(self, board, me):
        # Count empty squares adjacent to an opponent's discs.
        # These squares represent potential future mobility.
        directions = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1)
        ]

        def potential_moves(player):
            potential = set()

            for row in range(8):
                for col in range(8):
                    if board[row, col] != -player:
                        continue

                    for dr, dc in directions:
                        r = row + dr
                        c = col + dc

                        if 0 <= r < 8 and 0 <= c < 8:
                            if board[r, c] == 0:
                                potential.add((r, c))

            return len(potential)

        return potential_moves(me) - potential_moves(-me)


    # Reward positions where we have more legal moves than the opponent.
    def mobilityScore(self, board, me):
        game = reversi()
        game.board = board
        return len(game.legal_moves(me)) - len(game.legal_moves(-me))

    def positionScore(self, board, me):
        return int(np.sum(self.weights * board)) * me
    

    # stability
    # Approximate stability by counting edge pieces connected to
    # an owned corner. These pieces cannot be flipped later.
    def stabilityScore(self, board, me):
        def stable_edge_count(player):
            # A set prevents the same stable piece from being counted twice.
            stable = set()

            corners = [
                (0, 0),
                (0, 7),
                (7, 0),
                (7, 7)
            ]

            # Directions along the two edges connected to each corner
            directions = {
                (0, 0): [(0, 1), (1, 0)],
                (0, 7): [(0, -1), (1, 0)],
                (7, 0): [(0, 1), (-1, 0)],
                (7, 7): [(0, -1), (-1, 0)]
            }

            for corner in corners:
                row, col = corner

                if board[row, col] != player:
                    continue

                stable.add(corner)

                for dr, dc in directions[corner]:
                    r = row + dr
                    c = col + dc

                    while 0 <= r < 8 and 0 <= c < 8:
                        if board[r, c] != player:
                            break

                        stable.add((r, c))
                        r += dr
                        c += dc

            return len(stable)

        my_stable = stable_edge_count(me)
        opponent_stable = stable_edge_count(-me)

        return my_stable - opponent_stable


    # Opening: prioritize mobility and board position while keeping
    # piece count low because having more pieces early is not always beneficial.
    def openingScore(self, board, me):
        return (
            30 * self.cornerScore(board, me)
            + 10 * self.mobilityScore(board, me)
            + 1 * self.positionScore(board, me)
            + 0.1 * self.pieceScore(board, me)
            + 4 * self.potentialMobilityScore(board, me)
        )
    # Midgame: continue emphasizing mobility while introducing
    # stability as control of corners and edges becomes more important.

    def midgameScore(self, board, me):
        return (
            35 * self.cornerScore(board, me)
            + 8 * self.mobilityScore(board, me)
            + 1 * self.positionScore(board, me)
            + 5 * self.pieceScore(board, me)
            + 3 * self.potentialMobilityScore(board, me)
        )
    # Endgame: increase piece count and stability weights because
    # the final piece differential determines the winner.

    def endgameScore(self, board, me):
        return (
            40 * self.cornerScore(board, me)
            + 2 * self.mobilityScore(board, me)
            + 1 * self.positionScore(board, me)
            + 10 * self.pieceScore(board, me)
            + 10 * self.stabilityScore(board, me)
            + 1 * self.potentialMobilityScore(board, me)

        )


