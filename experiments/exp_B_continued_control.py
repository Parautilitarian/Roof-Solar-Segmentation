"""v3.1 B-continued (protocol 1): continue CA L + CA U Mean Teacher from B's selected Teacher
for the same extra budget as F. Main model: Teacher at the last step; CA-val best is secondary.
"""
import hashlib
from pathlib import Path

from common import trainers
from common.protocol_v3 import read_semi_split_records, verify_processed


def parse_args(argv=None):
    p = trainers.build_parser(__doc__, mean_teacher=True, rampup_default=1000)
    p.add_argument("--init_checkpoint", required=True, help="Experiment B best_model.pth (same seed)")
    return p.parse_args(argv)


def main(argv=None):
    args = trainers.finalize_args(parse_args(argv), mean_teacher=True)
    args.init_checkpoint = str(Path(args.init_checkpoint).resolve())
    verify_processed(args.ca_root, "CA")
    split_path = trainers.split_path_of(args)
    split_hash = hashlib.sha256(split_path.read_bytes()).hexdigest()
    state, init_hash, b_cfg = trainers.load_source_b(args, split_hash)
    labeled, unlabeled, _ = read_semi_split_records(args.ca_root, split_path, args.seed, args.label_ratio)

    def init():
        model = trainers.build_model(args)
        model.load_state_dict(state, strict=True)
        return model

    return trainers.run_mean_teacher(
        args, experiment="B_continued", method="mean_teacher_continued_control", labeled_records=labeled,
        unlabeled_domains=[("CA_U", [Path(args.ca_root) / r["image"] for r in unlabeled])],
        init_student=init, split_hash=split_hash, labeled_stream_seed=args.seed + 2000,
        unlabeled_stream_seed=args.seed + 3000, continuation=True,
        extra_config=dict(init_checkpoint_sha256=init_hash, additional_budget=args.max_iters,
                          source_b_best_iter=b_cfg.get("best_iter")))


if __name__ == "__main__":
    main()
