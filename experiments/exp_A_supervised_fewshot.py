"""v3.1 A: supervised baseline on CA L only (random init). Main model: EMA copy selected on CA val.

Training never opens CA test, CT or NY data; final evaluation is evaluate_final.py.
"""
import hashlib

from common import trainers
from common.protocol_v3 import read_semi_split_records, verify_processed


def parse_args(argv=None):
    return trainers.build_parser(__doc__).parse_args(argv)


def main(argv=None):
    args = trainers.finalize_args(parse_args(argv))
    verify_processed(args.ca_root, "CA")
    split_path = trainers.split_path_of(args)
    labeled, _, _ = read_semi_split_records(args.ca_root, split_path, args.seed, args.label_ratio)
    return trainers.run_supervised(
        args, experiment="A", method="supervised_ema", labeled_records=labeled,
        init_model=lambda: trainers.build_model(args),
        split_hash=hashlib.sha256(split_path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
