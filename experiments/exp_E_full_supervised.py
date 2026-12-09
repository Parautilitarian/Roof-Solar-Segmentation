"""v3.1 E: full-label reference on all CA train images (same init as A). Main model: EMA copy.

E is a reference level, not a compared method. No test data accessed during training.
"""
import hashlib

from common import trainers
from common.protocol_v3 import split_records, verify_processed


def parse_args(argv=None):
    return trainers.build_parser(__doc__).parse_args(argv)


def main(argv=None):
    args = trainers.finalize_args(parse_args(argv))
    verify_processed(args.ca_root, "CA")
    split_path = trainers.split_path_of(args)
    records = [dict(image=r["image"], mask=r["mask"]) for r in split_records(args.ca_root, "train")]
    return trainers.run_supervised(
        args, experiment="E", method="supervised_ema_full_labels", labeled_records=records,
        init_model=lambda: trainers.build_model(args),
        split_hash=hashlib.sha256(split_path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
