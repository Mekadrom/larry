import argparse
import logging
from pathlib import Path

from larry.common.utils.avg_checkpoints.average_checkpoints import CheckpointAverageCalculator
from larry.common.utils.git_utils import WorkingTree

log = logging.getLogger(__name__)


def main() -> None:
    """Main entrypoint for averaging checkpoints."""
    argparser = argparse.ArgumentParser(
        prog="avg_checkpoints",
        description="Utility entrypoint for model checkpoint averaging.",
    )

    argparser.add_argument(
        "--allow_dirty",
        action="store_true",
        help="Run even when the git working tree has uncommitted changes."
    )

    argparser.add_argument(
        "--logdir",
        type=Path,
        required=True,
        help="A path specifying where to find the run's logs, combined with --run_name."
    )

    argparser.add_argument(
        "--run_name",
        type=Path,
        required=True,
        help="A path specifying where to find the checkpoint dirs."
    )

    argparser.add_argument(
        "--checkpoints",
        type=str,
        required=True,
        help="Either a comma-delimited list of specific checkpoints to average together or a ... delimited start and "
             "end checkpoint to a range of checkpoints to average."
    )

    args = argparser.parse_args()
    WorkingTree.ensure_clean(args.allow_dirty)

    run_dir = Path(args.logdir).expanduser().resolve() / args.run_name

    checkpoint_dirs: list[Path] = []
    if ',' in args.checkpoints:
        # assume list of checkpoint dirs specified by either 'checkpoint-######' or just '######'
        # e.g.
        # "checkpoint-90000, checkpoint-95000, checkpoint-100000"
        # or
        # "90000, 95000, 100000"
        # spaces between commas and next entries are trimmed so whitespace doesn't matter
        csvs = [s.strip() for s in args.checkpoints.split(',')]
        for checkpoint in csvs:
            if not checkpoint.startswith('checkpoint-'):
                checkpoint = 'checkpoint-' + checkpoint

            checkpoint_dir_path = run_dir / checkpoint
            if not checkpoint_dir_path.exists():
                raise ValueError(f"Checkpoint directory does not exist: {checkpoint_dir_path}")

            checkpoint_dirs.append(checkpoint_dir_path)
    elif '...' in args.checkpoints:
        # assume range of checkpoints dirs specified by either checkpoint-######' or just '######'
        # e.g.
        # "checkpoint-90000...checkpoint-100000"
        # or
        # "90000...100000"
        # no spaces please
        csvs = args.checkpoints.split('...')
        if len(csvs) != 2:
            raise ValueError(f"Please only provide a lower and upper bound for now. Received: {args.checkpoints}")

        start = csvs[0]
        end = csvs[-1]
        if not start.startswith('checkpoint-'):
            start = 'checkpoint-' + start

        if not end.startswith('checkpoint-'):
            end = 'checkpoint-' + end

        start_step = int(start.split('-')[-1])
        end_step = int(end.split('-')[-1])

        all_checkpoint_dirs = [d for d in run_dir.iterdir() if d.is_dir()]
        for checkpoint_dir in all_checkpoint_dirs:
            if not checkpoint_dir.name.removeprefix("checkpoint-").isdigit():
                continue

            step = int(checkpoint_dir.name.split('-')[-1])
            if start_step <= step <= end_step:
                checkpoint_dirs.append(checkpoint_dir)
    else:
        raise ValueError(f"Incorrectly configured --checkpoints: {args.checkpoints}")

    CheckpointAverageCalculator(run_dir, checkpoint_dirs).calculate_and_save()
