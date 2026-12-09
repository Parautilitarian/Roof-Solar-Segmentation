"""Read-only preflight (stdlib; --pixels needs NumPy/Pillow). --pixels checks every image/mask,
including evaluation references; this audit is never used for model selection or statistics."""
import argparse
import json
from pathlib import Path

from common.protocol_v3 import DEFAULT_DATA, adaptation_paths, data_signature, read_semi_split_records, verify_processed


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data_root', default=str(DEFAULT_DATA))
    for domain in ('ca', 'ct', 'ny'):
        p.add_argument(f'--{domain}_root', default=None)
    p.add_argument('--domains', nargs='+', default=['CA', 'CT', 'NY'], choices=['CA', 'CT', 'NY'])
    p.add_argument('--pixels', action='store_true')
    p.add_argument('--output', default=None)
    args = p.parse_args(argv)
    report = {}
    for domain in args.domains:
        root = Path(getattr(args, f'{domain.lower()}_root') or Path(args.data_root) / domain)
        try:
            entry = verify_processed(root, domain)
            entry['signature'] = data_signature(root)
            if domain != 'CA':
                entry['adapt_images'] = len(adaptation_paths(root, domain))
            else:
                entry['semi_counts'] = {}
                for seed in (42, 43, 44):
                    labeled, unlabeled, ratio = read_semi_split_records(root, root / 'semi_splits.json', seed)
                    entry['semi_counts'][seed] = {'L': len(labeled), 'U': len(unlabeled), 'ratio': ratio}
            if args.pixels:
                import numpy as np
                from PIL import Image
                checked = 0
                for split in ('train', 'val', 'test'):
                    for image in sorted((root / 'images' / split).glob('*.png')):
                        with Image.open(image) as im, Image.open(root / 'masks_mmseg' / split / image.name) as mask:
                            im.load()
                            values = np.asarray(mask)
                            if im.mode != 'RGB' or im.size != mask.size or values.ndim != 2 or not set(np.unique(values)) <= {0, 1}:
                                raise ValueError(f'Invalid image/mask pair: {image}')
                        checked += 1
                entry['pixel_pairs_checked'] = checked
            entry['status'] = 'passed'
        except (ValueError, KeyError, OSError) as exc:
            entry = {'status': 'blocked', 'reason': str(exc)}
        report[domain] = entry
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        Path(args.output).write_text(text, encoding='utf-8')
    return int(any(item['status'] != 'passed' for item in report.values()))


if __name__ == '__main__':
    raise SystemExit(main())
