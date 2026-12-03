"""Plot exact per-epoch EGNN DDP training loss from a completed/resumed log.

Only ``train_loss=`` lines are used. Older logs containing sampled step losses
or interleaved jobs are deliberately not treated as exact epoch summaries.
This script performs no model inference and does not modify checkpoints.
"""

import argparse
from pathlib import Path
import re
from statistics import fmean

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


NUMBER = r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?'
EPOCH_RE = re.compile(r'\bepoch=(\d+)\b')
LOSS_RE = re.compile(r'\btrain_loss=(' + NUMBER + r')\b')
X_ERROR_RE = re.compile(r'\btrain_x_error=(' + NUMBER + r')\b')


def read_epoch_losses(path):
    records = {}
    duplicates = 0
    with path.open('r', encoding='utf-8', errors='replace') as stream:
        for line in stream:
            epoch = EPOCH_RE.search(line)
            loss = LOSS_RE.search(line)
            if epoch is None or loss is None:
                continue
            key = int(epoch.group(1))
            if key in records:
                duplicates += 1
            x_error = X_ERROR_RE.search(line)
            records[key] = (float(loss.group(1)),
                            float(x_error.group(1)) if x_error else None)
    if not records:
        raise ValueError(
            f'No exact epoch train_loss lines in {path}. '
            'Use the updated resume log; older step-only logs cannot provide '
            'exact epoch means.'
        )
    return records, duplicates


def rolling_mean(values, window):
    return [fmean(values[max(0, i - window + 1):i + 1])
            for i in range(len(values))]


def plot(records, output_prefix, window, recent):
    epochs = sorted(records)
    losses = [records[e][0] for e in epochs]
    x_errors = [records[e][1] for e in epochs]
    smooth_loss = rolling_mean(losses, window)
    have_x_error = all(value is not None for value in x_errors)
    smooth_x_error = rolling_mean(x_errors, window) if have_x_error else None

    def save_view(start, suffix):
        xs = epochs[start:]
        ys = losses[start:]
        nrows = 2 if have_x_error else 1
        fig, axes = plt.subplots(nrows, 1, sharex=True,
                                 figsize=(10, 6.3 if have_x_error else 4.1),
                                 layout='constrained')
        axes = list(axes) if have_x_error else [axes]
        axes[0].plot(xs, ys, color='#8aa5bd', linewidth=1, marker='o',
                     markersize=2.5, label='Epoch mean')
        axes[0].plot(xs, smooth_loss[start:], color='#0b559f', linewidth=2.2,
                     label=f'{window}-epoch rolling mean')
        axes[0].set_ylabel('Train loss')
        axes[0].legend(frameon=False, loc='best')
        if have_x_error:
            axes[1].plot(xs, x_errors[start:], color='#d8ad83', linewidth=1,
                         marker='o', markersize=2.5)
            axes[1].plot(xs, smooth_x_error[start:], color='#b35c19', linewidth=2.2)
            axes[1].set_ylabel('Train x_error')
        axes[-1].set_xlabel('Epoch')
        for ax in axes:
            ax.grid(alpha=0.25)
            ax.spines[['top', 'right']].set_visible(False)
        fig.suptitle('MS-CGen EGNN training trend (training set only)', fontsize=12)
        for extension in ('.png', '.pdf'):
            destination = output_prefix.with_name(output_prefix.name + suffix).with_suffix(extension)
            fig.savefig(destination, dpi=200)
            print(destination)
        plt.close(fig)

    save_view(0, '')
    if recent > 0 and len(epochs) > recent:
        save_view(len(epochs) - recent, f'_last{recent}')

    print(f'Epochs: {epochs[0]}–{epochs[-1]} ({len(epochs)} summaries)')
    print(f'Latest train_loss: {losses[-1]:.6f}')
    if len(losses) >= 2 * window:
        previous = fmean(losses[-2 * window:-window])
        current = fmean(losses[-window:])
        change = 100 * (current / previous - 1) if previous else float('nan')
        print(f'Previous {window}-epoch mean: {previous:.6f}')
        print(f'Latest {window}-epoch mean: {current:.6f} ({change:+.2f}%)')
    print('These are training metrics; no validation loss is available in this log.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log', type=Path, required=True,
                        help='Log produced by the updated EGNN DDP trainer')
    parser.add_argument('--output-prefix', type=Path,
                        help='Output prefix; defaults beside the log')
    parser.add_argument('--window', type=int, default=10,
                        help='Rolling mean window in epochs (default: 10)')
    parser.add_argument('--recent', type=int, default=50,
                        help='Also save a last-N-epoch view (default: 50)')
    args = parser.parse_args()
    if args.window < 1 or args.recent < 0:
        parser.error('--window must be positive and --recent must be nonnegative')
    log = args.log.expanduser().resolve()
    if not log.is_file():
        parser.error(f'Log does not exist: {log}')
    output = args.output_prefix or log.with_name(log.stem + '_loss_trend')
    output = output.expanduser().resolve()
    if output.suffix in ('.png', '.pdf'):
        output = output.with_suffix('')
    output.parent.mkdir(parents=True, exist_ok=True)
    records, duplicates = read_epoch_losses(log)
    if duplicates:
        print(f'Warning: {duplicates} duplicate epoch summaries; kept the last in log order.')
    plot(records, output, args.window, args.recent)


if __name__ == '__main__':
    main()
