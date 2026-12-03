"""Generate seeded outcome data using a fast, verified bitboard game engine."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FULL = (1 << 64) - 1
NOT_A = FULL ^ 0x0101010101010101
NOT_H = FULL ^ 0x8080808080808080
DIRECTIONS = ((8, FULL), (-8, FULL), (1, NOT_H), (-1, NOT_A),
              (9, NOT_H), (-9, NOT_A), (7, NOT_A), (-7, NOT_H))
CORNERS = (1 << 0) | (1 << 7) | (1 << 56) | (1 << 63)
WEIGHTS = (
    100,-20,10,5,5,10,-20,100, -20,-50,-2,-2,-2,-2,-50,-20,
    10,-2,1,1,1,1,-2,10, 5,-2,1,0,0,1,-2,5,
    5,-2,1,0,0,1,-2,5, 10,-2,1,1,1,1,-2,10,
    -20,-50,-2,-2,-2,-2,-50,-20, 100,-20,10,5,5,10,-20,100,
)
WEIGHT_MASKS = tuple((value, sum(1 << i for i, weight in enumerate(WEIGHTS) if weight == value))
                    for value in set(WEIGHTS) if value)


def shift(bits, direction):
    distance, mask = direction
    bits &= mask
    return ((bits << distance) & FULL) if distance > 0 else bits >> -distance


def legal_moves(player, opponent):
    empty = FULL ^ (player | opponent)
    moves = 0
    for direction in DIRECTIONS:
        line = shift(player, direction) & opponent
        for _ in range(5):
            line |= shift(line, direction) & opponent
        moves |= shift(line, direction) & empty
    return moves


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def apply_move(player, opponent, move):
    flips = 0
    for direction in DIRECTIONS:
        cursor = shift(move, direction)
        captured = 0
        while cursor & opponent:
            captured |= cursor
            cursor = shift(cursor, direction)
        if cursor & player:
            flips |= captured
    return player | move | flips, opponent ^ flips


def from_board(board):
    flat = np.asarray(board).reshape(-1)
    return (sum(1 << i for i in np.flatnonzero(flat == 1).tolist()),
            sum(1 << i for i in np.flatnonzero(flat == -1).tolist()))


def to_board(player, opponent):
    board = np.zeros(64, dtype=np.int8)
    for bit in bits(player):
        board[bit.bit_length() - 1] = 1
    for bit in bits(opponent):
        board[bit.bit_length() - 1] = -1
    return board


def stable_edges(player):
    stable = 0
    for corner, steps in ((0, (1, 8)), (7, (-1, 8)), (56, (1, -8)), (63, (-1, -8))):
        if player & (1 << corner):
            stable |= 1 << corner
            for step in steps:
                for offset in range(1, 8):
                    bit = 1 << (corner + step * offset)
                    if not player & bit:
                        break
                    stable |= bit
    return stable.bit_count()


def heuristic(player, opponent):
    empty = FULL ^ (player | opponent)
    empties = empty.bit_count()
    corners = (player & CORNERS).bit_count() - (opponent & CORNERS).bit_count()
    mobility = legal_moves(player, opponent).bit_count() - legal_moves(opponent, player).bit_count()
    position = sum(weight * ((player & mask).bit_count() - (opponent & mask).bit_count())
                   for weight, mask in WEIGHT_MASKS)
    pieces = player.bit_count() - opponent.bit_count()
    adjacent_player = adjacent_opponent = 0
    for direction in DIRECTIONS:
        adjacent_player |= shift(player, direction)
        adjacent_opponent |= shift(opponent, direction)
    potential = (adjacent_opponent & empty).bit_count() - (adjacent_player & empty).bit_count()
    if empties > 44:
        return 30*corners + 10*mobility + position + 0.1*pieces + 4*potential
    if empties > 16:
        return 35*corners + 8*mobility + position + 5*pieces + 3*potential
    stability = stable_edges(player) - stable_edges(opponent)
    return 40*corners + 2*mobility + position + 10*pieces + 10*stability + potential


def search(player, opponent, depth, alpha, beta):
    moves = legal_moves(player, opponent)
    if not moves:
        if not legal_moves(opponent, player):
            return 1000 * (player.bit_count() - opponent.bit_count())
        return -search(opponent, player, max(0, depth - 1), -beta, -alpha)
    if depth == 0:
        return heuristic(player, opponent)
    best = -float('inf')
    for move in sorted(bits(moves), key=lambda bit: WEIGHTS[bit.bit_length()-1], reverse=True):
        next_player, next_opponent = apply_move(player, opponent, move)
        value = -search(next_opponent, next_player, depth - 1, -beta, -alpha)
        best = max(best, value)
        alpha = max(alpha, value)
        if alpha >= beta:
            break
    return best


def select_move(player, opponent, strategy, rng, epsilon):
    moves = list(bits(legal_moves(player, opponent)))
    if strategy == 0 or rng.random() < epsilon:
        return rng.choice(moves)
    if strategy == 1:  # Greedy flips; ties follow board order.
        return max(moves, key=lambda move: opponent.bit_count() - apply_move(player, opponent, move)[1].bit_count())
    corners = [move for move in moves if move & CORNERS]
    if corners:
        return corners[0]
    best, best_score = moves[0], -float('inf')
    for move in sorted(moves, key=lambda bit: WEIGHTS[bit.bit_length()-1], reverse=True):
        next_player, next_opponent = apply_move(player, opponent, move)
        value = -search(next_opponent, next_player, strategy - 1, -float('inf'), -best_score)
        if value > best_score:
            best, best_score = move, value
    return best


def simulate_game(job):
    game_id, seed = job
    rng = random.Random(seed + game_id)
    # 15% random/mixed, 20% greedy/minimax, 50% depth-2 self-play,
    # 15% depth-3 versus depth-2. Colors are randomized independently.
    probability = rng.random()
    strategies = [0, 1] if probability < .15 else [1, 2] if probability < .35 else [2, 2] if probability < .85 else [3, 2]
    rng.shuffle(strategies)
    white, black = (1 << 27) | (1 << 36), (1 << 28) | (1 << 35)
    turn, ply = 1, 0
    history = []
    while True:
        player, opponent = (white, black) if turn == 1 else (black, white)
        if not legal_moves(player, opponent):
            if not legal_moves(opponent, player):
                break
            turn = -turn
            continue
        history.append((player, opponent, turn))
        # A common random opening and exploration diversify reachable states.
        epsilon = 1.0 if ply < 6 else 0.15
        move = select_move(player, opponent, strategies[turn == -1], rng, epsilon)
        player, opponent = apply_move(player, opponent, move)
        white, black = (player, opponent) if turn == 1 else (opponent, player)
        turn, ply = -turn, ply + 1
    outcome = (white.bit_count() - black.bit_count()) / 64.0
    return (np.stack([to_board(player, opponent) for player, opponent, _ in history]),
            np.array([outcome * turn for _, _, turn in history], dtype=np.float32),
            np.full(len(history), game_id, dtype=np.int32))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--games', type=int, default=6000)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=20261202)
    parser.add_argument('--output', type=Path, default=ROOT / 'training_data/reversi_v4.npz')
    args = parser.parse_args()
    if args.games < 10 or args.workers < 1:
        parser.error('Use at least ten games and one worker.')
    if args.output.exists():
        parser.error(f'Output already exists: {args.output}; choose a new path.')
    started = time.perf_counter()
    boards, labels, ids = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, (X, y, game_ids) in enumerate(pool.map(simulate_game, ((i, args.seed) for i in range(args.games)), chunksize=4), 1):
            boards.append(X)
            labels.append(y)
            ids.append(game_ids)
            if index % 100 == 0 or index == args.games:
                print(f'Generated {index}/{args.games} games in {time.perf_counter()-started:.1f}s', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, X=np.concatenate(boards), y=np.concatenate(labels), game_ids=np.concatenate(ids))
    metadata = {'games': args.games, 'samples': sum(len(y) for y in labels), 'seed': args.seed,
                'workers': args.workers, 'seconds': time.perf_counter()-started,
                'policy_mix': '15% random/greedy, 20% greedy/depth2, 50% depth2/depth2, 15% depth3/depth2',
                'random_opening_plies': 6, 'exploration_probability': .15,
                'target': 'final piece differential / 64 from player-to-move perspective'}
    args.output.with_suffix('.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == '__main__':
    main()
