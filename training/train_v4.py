import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from training.model import ReversiValueNetwork, ReversiValueNetworkV4


@torch.inference_mode()
def evaluate(model, X, y, batch_size=4096):
    model.eval()
    predictions = torch.cat([model(X[start:start+batch_size]).squeeze(1)
                             for start in range(0, len(X), batch_size)])
    errors = predictions - y
    return {'samples': len(y), 'mse': errors.square().mean().item(),
            'piece_mae': errors.abs().mean().item() * 64}


def split_games(game_ids, seed):
    games = np.unique(game_ids)
    np.random.default_rng(seed).shuffle(games)
    first, second = int(len(games) * .8), int(len(games) * .9)
    subsets = (games[:first], games[first:second], games[second:])
    if any(len(group) == 0 for group in subsets):
        raise ValueError('Not enough games for separate train, validation, and test sets.')
    assert not (set(subsets[0]) & set(subsets[1]) or set(subsets[0]) & set(subsets[2]) or set(subsets[1]) & set(subsets[2]))
    return {name: np.isin(game_ids, group) for name, group in zip(('train', 'validation', 'test'), subsets)}


def parameter_budget(model, destination):
    current = sum(parameter.numel() for parameter in model.parameters())
    if not all(parameter.dtype == torch.float32 for parameter in model.parameters()):
        raise ValueError('All model parameters must be FP32.')
    checkpoints = {}
    for path in (ROOT / 'checkpoints').glob('*.pt'):
        if path.resolve() == destination.resolve():
            continue
        state = torch.load(path, map_location='cpu', weights_only=True)
        if not all(tensor.dtype == torch.float32 for tensor in state.values()):
            raise ValueError(f'Non-FP32 checkpoint: {path}')
        checkpoints[path.name] = sum(tensor.numel() for tensor in state.values())
    total = current + sum(checkpoints.values())
    if total > 200000:
        raise ValueError(f'Combined checkpoint count {total} exceeds 200,000.')
    return {'candidate': current, 'existing_checkpoints': checkpoints, 'all_checkpoints_combined': total,
            'limit': 200000, 'dtype': 'float32', 'candidate_weight_bytes': current * 4}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'training_data/reversi_v4.npz')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--patience', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--learning-rate', type=float, default=0.0003)
    parser.add_argument('--seed', type=int, default=20261203)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    destination = ROOT / 'checkpoints/reversi_model_v4.pt'
    if destination.exists() and not args.overwrite:
        parser.error('V4 already exists; use --overwrite only to replace that candidate.')
    if min(args.epochs, args.patience, args.batch_size, args.threads) < 1 or args.learning_rate <= 0:
        parser.error('Training settings must be positive.')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    started = time.perf_counter()
    with np.load(args.data, allow_pickle=False) as data:
        X_np, y_np, game_ids = data['X'], data['y'], data['game_ids']
    if X_np.ndim != 2 or X_np.shape[1] != 64 or y_np.shape != (len(X_np),) or game_ids.shape != y_np.shape:
        raise ValueError('Expected X[n,64], y[n], and game_ids[n].')
    if not np.isin(X_np, [-1, 0, 1]).all() or not np.isfinite(y_np).all() or np.max(np.abs(y_np)) > 1:
        raise ValueError('Dataset has invalid board values or targets.')
    masks = split_games(game_ids, args.seed)
    splits = {name: (torch.from_numpy(X_np[mask].astype(np.float32)),
                     torch.from_numpy(y_np[mask].astype(np.float32))) for name, mask in masks.items()}
    split_counts = {name: {'games': len(np.unique(game_ids[mask])), 'positions': int(mask.sum())}
                    for name, mask in masks.items()}
    print('Whole-game splits:', json.dumps(split_counts), flush=True)

    model = ReversiValueNetworkV4().float()
    model.initialize_from_v3(torch.load(ROOT / 'checkpoints/reversi_model_v3.pt', map_location='cpu', weights_only=True))
    budget = parameter_budget(model, destination)
    print('Parameter budget:', json.dumps(budget), flush=True)
    baselines = {}
    for version in ('v1', 'v2', 'v3'):
        baseline = ReversiValueNetwork().float()
        baseline.load_state_dict(torch.load(ROOT / f'checkpoints/reversi_model_{version}.pt', map_location='cpu', weights_only=True))
        baselines[version] = baseline
    validation_baselines = {version: evaluate(baseline, *splits['validation']) for version, baseline in baselines.items()}
    print('Baseline validation:', json.dumps(validation_baselines), flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=3)
    X_train, y_train = splits['train']
    best = evaluate(model, *splits['validation'])['mse']
    best_epoch, stale = 0, 0
    torch.save(model.state_dict(), destination)
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        permutation = torch.randperm(len(X_train))
        total_loss = 0.0
        for indices in permutation.split(args.batch_size):
            boards = X_train[indices].reshape(-1, 8, 8)
            boards = torch.rot90(boards, int(torch.randint(4, ()).item()), dims=(1, 2))
            if torch.rand(()).item() < .5:
                boards = boards.flip(2)
            predictions = model(boards.reshape(-1, 64)).squeeze(1)
            loss = torch.nn.functional.mse_loss(predictions, y_train[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(indices)
        validation = evaluate(model, *splits['validation'])
        scheduler.step(validation['mse'])
        row = {'epoch': epoch, 'train_mse': total_loss / len(X_train), 'validation_mse': validation['mse'],
               'validation_piece_mae': validation['piece_mae'], 'learning_rate': optimizer.param_groups[0]['lr']}
        history.append(row)
        if validation['mse'] < best - 1e-6:
            best, best_epoch, stale = validation['mse'], epoch, 0
            torch.save(model.state_dict(), destination)
        else:
            stale += 1
        print(f'Epoch {epoch:02}: train MSE={row["train_mse"]:.6f}, val MSE={validation["mse"]:.6f}, '
              f'val piece MAE={validation["piece_mae"]:.3f}, elapsed={time.perf_counter()-started:.1f}s', flush=True)
        if stale >= args.patience:
            break

    model.load_state_dict(torch.load(destination, map_location='cpu', weights_only=True))
    validation = evaluate(model, *splits['validation'])
    tests = {version: evaluate(baseline, *splits['test']) for version, baseline in baselines.items()}
    tests['v4'] = evaluate(model, *splits['test'])
    empty = (splits['test'][0] == 0).sum(1)
    phase_masks = {'opening': empty > 44, 'midgame': (empty <= 44) & (empty > 16), 'endgame': empty <= 16}
    phases = {phase: {version: evaluate(net, splits['test'][0][mask], splits['test'][1][mask])
                      for version, net in (('v3', baselines['v3']), ('v4', model))}
              for phase, mask in phase_masks.items() if mask.any()}
    report = {'architecture': [64, 256, 128, 64, 1], 'type': 'supervised value MLP; no actor/policy head',
              'parameter_budget': budget, 'data': str(args.data.resolve()),
              'data_sha256': hashlib.sha256(args.data.read_bytes()).hexdigest(),
              'splits': split_counts, 'seed': args.seed, 'epochs_completed': len(history), 'best_epoch': best_epoch,
              'batch_size': args.batch_size, 'initial_learning_rate': args.learning_rate,
              'weight_decay': 0.0001, 'augmentation': 'random D4 rotations/reflections on training batches only',
              'validation_baselines': validation_baselines, 'validation_v4': validation,
              'test': tests, 'test_by_phase': phases, 'history': history,
              'seconds': time.perf_counter()-started, 'torch_version': torch.__version__,
              'numpy_version': np.__version__}
    report_path = ROOT / 'checkpoints/training_metrics_v4.json'
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot([row['epoch'] for row in history], [row['train_mse'] for row in history], label='Training, augmented')
    axis.plot([row['epoch'] for row in history], [row['validation_mse'] for row in history], label='Validation')
    axis.axhline(validation_baselines['v3']['mse'], color='gray', linestyle='--', label='V3 validation')
    axis.set(xlabel='Epoch', ylabel='Mean squared error', title='V4 value network: fresh-game training')
    axis.legend()
    axis.grid(alpha=.25)
    figure.tight_layout()
    figure.savefig(ROOT / 'checkpoints/training_loss_v4.png', dpi=150)
    plt.close(figure)
    print('Selected epoch:', best_epoch, flush=True)
    print('Held-out test results:', json.dumps(tests, indent=2), flush=True)
    print('Saved:', destination, report_path, flush=True)


if __name__ == '__main__':
    main()
