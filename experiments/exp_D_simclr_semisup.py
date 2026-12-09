"""v3.1 D: Mean Teacher on CA L + U; encoder from the same-seed C SimCLR export, other
parameters identical to the same-seed B initialization. Main model: Teacher (CA val best).
"""
import hashlib
from pathlib import Path

from common import trainers
from common.protocol_v3 import read_semi_split_records, verify_processed
from common.simclr_init import load_simclr_encoder
from common.v2_training import architecture_name


def parse_args(argv=None):
    p = trainers.build_parser(__doc__, mean_teacher=True, rampup_default=1500)
    p.add_argument("--pretrained_encoder", default=None, help="simclr_encoder.pth exported by C (same seed)")
    p.add_argument("--simclr_weights", default=None, help="Alias of --pretrained_encoder")
    return p.parse_args(argv)


def main(argv=None):
    args = trainers.finalize_args(parse_args(argv), mean_teacher=True)
    encoder_arg = args.pretrained_encoder or args.simclr_weights
    if not encoder_arg:
        raise ValueError("Experiment D requires --pretrained_encoder; random initialization is not allowed")
    args.pretrained_encoder, args.simclr_weights = str(Path(encoder_arg).resolve()), None
    verify_processed(args.ca_root, "CA")
    split_path = trainers.split_path_of(args)
    split_hash = hashlib.sha256(split_path.read_bytes()).hexdigest()
    enc_state, enc_hash, _ = load_simclr_encoder(args.pretrained_encoder, args, split_hash)
    labeled, unlabeled, _ = read_semi_split_records(args.ca_root, split_path, args.seed, args.label_ratio)

    def init():
        model = trainers.build_model(args)
        model.load_encoder_weights(enc_state)
        return model

    return trainers.run_mean_teacher(
        args, experiment="D", method="mean_teacher_simclr_init", labeled_records=labeled,
        unlabeled_domains=[("CA_U", [Path(args.ca_root) / r["image"] for r in unlabeled])],
        init_student=init, split_hash=split_hash,
        extra_config=dict(encoder_checkpoint_sha256=enc_hash,
                          architecture=architecture_name(args.norm_type, args.gn_groups, suffix="_simclr_init")))


if __name__ == "__main__":
    main()
