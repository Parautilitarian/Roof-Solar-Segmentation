"""v3.1 B: Mean Teacher on CA L + CA U (same init as A). Main model: Teacher selected on CA val.

No test data accessed during training.
"""
import hashlib
from pathlib import Path

from common import trainers
from common.protocol_v3 import read_semi_split_records, verify_processed
from common.trainers import compute_unsupervised_loss, update_teacher_ema  # noqa: F401 (compatibility)
from common.datasets_and_eval import collate_labeled  # noqa: F401 (compatibility)


def parse_args(argv=None):
    return trainers.build_parser(__doc__, mean_teacher=True, rampup_default=1500).parse_args(argv)


def main(argv=None):
    args = trainers.finalize_args(parse_args(argv), mean_teacher=True)
    verify_processed(args.ca_root, "CA")
    split_path = trainers.split_path_of(args)
    labeled, unlabeled, _ = read_semi_split_records(args.ca_root, split_path, args.seed, args.label_ratio)
    u_paths = [Path(args.ca_root) / r["image"] for r in unlabeled]
    return trainers.run_mean_teacher(
        args, experiment="B", method="mean_teacher", labeled_records=labeled,
        unlabeled_domains=[("CA_U", u_paths)], init_student=lambda: trainers.build_model(args),
        split_hash=hashlib.sha256(split_path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
