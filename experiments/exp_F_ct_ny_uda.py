"""v3.1 F (protocol 2): CA L supervision + CT/NY adapt images (no masks), joint Mean Teacher
from B's selected Teacher. --target_domains CT or NY gives the optional F-CT / F-NY ablations.
Main model: Teacher at the last step; CA-val best is secondary. Test sets are never opened.
"""
import hashlib
from pathlib import Path

from common import trainers
from common.protocol_v3 import (adaptation_paths, check_control, data_signature, read_semi_split_records,
                                verify_processed)


def parse_args(argv=None):
    p = trainers.build_parser(__doc__, mean_teacher=True, rampup_default=1000)
    p.add_argument("--init_checkpoint", required=True, help="Experiment B best_model.pth (same seed)")
    p.add_argument("--b_continued_work_dir", required=True,
                   help="seed_<s>/<mode> directory of the matching B-continued run")
    p.add_argument("--target_domains", default="CT,NY", choices=["CT,NY", "CT", "NY"],
                   help="CT,NY = F (1:1 alternating batches); CT or NY = single-domain ablation")
    return p.parse_args(argv)


def main(argv=None):
    args = trainers.finalize_args(parse_args(argv), mean_teacher=True)
    args.init_checkpoint = str(Path(args.init_checkpoint).resolve())
    domains = args.target_domains.split(",")
    experiment = "F" if len(domains) == 2 else f"F_{domains[0]}"
    verify_processed(args.ca_root, "CA")
    split_path = trainers.split_path_of(args)
    split_hash = hashlib.sha256(split_path.read_bytes()).hexdigest()
    state, init_hash, b_cfg = trainers.load_source_b(args, split_hash)
    labeled, _, _ = read_semi_split_records(args.ca_root, split_path, args.seed, args.label_ratio)
    roots = {"CT": args.ct_root, "NY": args.ny_root}
    targets = [(d, adaptation_paths(roots[d], d)) for d in domains]

    def init():
        model = trainers.build_model(args)
        model.load_state_dict(state, strict=True)
        return model

    return trainers.run_mean_teacher(
        args, experiment=experiment, method="mean_teacher_joint_uda" if len(domains) == 2 else "mean_teacher_single_domain_uda",
        labeled_records=labeled, unlabeled_domains=targets, init_student=init, split_hash=split_hash,
        labeled_stream_seed=args.seed + 2000, unlabeled_stream_seed=args.seed + 3000, continuation=True,
        control_check=lambda cfg: check_control(args.b_continued_work_dir, cfg), write_target_history=True,
        extra_config=dict(init_checkpoint_sha256=init_hash, additional_budget=args.max_iters,
                          source_b_best_iter=b_cfg.get("best_iter"), protocol=2,
                          target_domains=domains, target_sampling="CT:NY = 1:1, alternating full batches, CT first"
                          if len(domains) == 2 else f"{domains[0]} only",
                          target_data_signature={d: data_signature(roots[d]) for d in domains},
                          target_counts={d: len(p) for d, p in targets}))


if __name__ == "__main__":
    main()
