"""CA/CT/NY protocol checks and manifest readers; importing this module needs only the standard library.

Training code validates manifests and never reads target-domain reference pixels.
Spatial separation is attested by the preprocessing audit, not inferred from filenames here.
"""
import csv
import hashlib
import json
import os
from pathlib import Path

# Default data location: $DATA_ROOT if set (as the launchers do), else <project>/data/processed.
DEFAULT_DATA = Path(os.environ.get('DATA_ROOT') or Path(__file__).resolve().parents[2] / 'data' / 'processed')
DOMAINS = ('CA', 'CT', 'NY')


def add_data_args(parser):
    parser.add_argument('--ca_root', default=str(DEFAULT_DATA / 'CA'))
    parser.add_argument('--ct_root', default=str(DEFAULT_DATA / 'CT'))
    parser.add_argument('--ny_root', default=str(DEFAULT_DATA / 'NY'))


def root_for(args, domain):
    return Path(getattr(args, f'{domain.lower()}_root'))


def read_json(path):
    with Path(path).open(encoding='utf-8-sig') as stream:
        return json.load(stream)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def safe_file(root, relative, prefix):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root / prefix) or not path.is_file():
        raise ValueError(f'Missing file or invalid path: {relative}')
    return path


def verify_processed(root, domain=None):
    root = Path(root)
    for name in ('pv_dataset.json', 'split.csv', 'stats.json', 'metadata.jsonl'):
        if not (root / name).is_file():
            raise ValueError(f'Incomplete processed dataset: {root / name}; finish preprocessing first')
    meta, stats = read_json(root / 'pv_dataset.json'), read_json(root / 'stats.json')
    actual_domain = meta.get('domain')
    if actual_domain not in set(DOMAINS) or (domain and actual_domain != domain):
        raise ValueError(f'Unexpected domain {actual_domain!r}, expected {domain!r}')
    if meta.get('task') != 'solar_pv_array_segmentation' or meta.get('classes') != ['background', 'solar_pv_array'] or not meta.get('label_source'):
        raise ValueError('Explicit solar PV label provenance and two-class encoding are required')
    if meta.get('is_smoke') or stats.get('is_smoke'):
        raise ValueError('Partial preprocessing smoke datasets cannot be used for this protocol')
    if stats.get('spatial_audit', {}).get('passed') is not True:
        raise ValueError('A passing preprocessing spatial audit is required')
    manifest_names = {'split_csv_sha256': 'split.csv', 'pv_dataset_json_sha256': 'pv_dataset.json',
                      'metadata_jsonl_sha256': 'metadata.jsonl',
                      'adaptation_images_json_sha256': 'adaptation_images.json',
                      'test_samples_json_sha256': 'test_samples.json',
                      'semi_splits_json_sha256': 'semi_splits.json'}
    for key, expected in stats.get('manifest_hashes', {}).items():
        if key in manifest_names and digest(root / manifest_names[key]) != expected:
            raise ValueError(f'Preprocessing manifest changed: {root / manifest_names[key]}')
    rows = split_rows(root)
    seen, declared, blocks, sources, counts = set(), set(), {}, {}, {}
    for row in rows:
        split, chip = row['split'], row['chip']
        if split not in {'train', 'val', 'test'} or Path(chip).name != chip or chip in seen:
            raise ValueError(f'Invalid/duplicate split record: {row}')
        if row.get('domain') != actual_domain:
            raise ValueError('Mixed domains in split.csv')
        role = split if actual_domain == 'CA' else {'train': 'adapt', 'test': 'test'}.get(split)
        if not role or row.get('role') != role:
            raise ValueError('Invalid target role; target val is excluded from the main protocol')
        if actual_domain == 'CT' and row.get('original_split') != {'train': 'train', 'test': 'valid'}[split]:
            raise ValueError('CT original train/valid mapping changed')
        expected_image = f'images/{split}/{chip}'
        if row.get('image') != expected_image or row.get('mask') != f'masks_mmseg/{split}/{chip}':
            raise ValueError('Manifest paths do not match split and chip')
        safe_file(root, expected_image, f'images/{split}')
        for key, mapping in (('block', blocks), ('source_id', sources)):
            value = row.get(key)
            if not value or (value in mapping and mapping[value] != split):
                raise ValueError(f'Missing or leaking {key}: {value}')
            mapping[value] = split
        seen.add(chip)
        declared.add((split, chip))
        counts[split] = counts.get(split, 0) + 1
    actual = {(split, p.name) for split in ('train', 'val', 'test') for p in (root / 'images' / split).glob('*.png')}
    if not rows or declared != actual:
        raise ValueError('split.csv does not match the complete image pool')
    expected_counts = {k: v for k, v in stats.get('counts_by_split', {}).items() if v}
    if counts != expected_counts:
        raise ValueError('stats.json sample counts disagree with split.csv')
    return {'domain': actual_domain, 'counts': counts, 'spatial_audit_passed': True}


def domain_ready(root, domain):
    try:
        verify_processed(root, domain)
        return True, None
    except (ValueError, OSError, KeyError) as exc:
        return False, str(exc)


def data_signature(root):
    info = verify_processed(root)
    names = ['split.csv', 'pv_dataset.json', 'stats.json', 'metadata.jsonl']
    names += ['semi_splits.json'] if info['domain'] == 'CA' else ['adaptation_images.json', 'test_samples.json']
    return {name: digest(Path(root) / name) for name in names}


def split_rows(root):
    with (Path(root) / 'split.csv').open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def split_records(root, split):
    """Image/mask records of one physical split (CA train/val/test) from split.csv."""
    root = Path(root)
    records = []
    for row in sorted(split_rows(root), key=lambda r: r['chip']):
        if row['split'] != split:
            continue
        safe_file(root, row['image'], f'images/{split}')
        safe_file(root, row['mask'], f'masks_mmseg/{split}')
        records.append(dict(image=row['image'], mask=row['mask'], chip=row['chip'],
                            block=row['block'], source_id=row['source_id']))
    if not records:
        raise ValueError(f'No {split} records in {root}')
    return records


def read_semi_split_records(root, split_file, seed, expected_ratio=None):
    """Exact, disjoint L/U partition of the existing train images (no mask reads)."""
    root = Path(root).resolve()
    document = read_json(split_file)
    part = document['seeds'][str(seed)]
    labeled, unlabeled = part['labeled'], part['unlabeled']
    if not labeled or not unlabeled:
        raise ValueError('Both labeled and unlabeled partitions must be nonempty')
    lpaths, upaths = [], []
    for record in labeled:
        if set(record) != {'image', 'mask'}:
            raise ValueError(f'Invalid labeled record: {record}')
        image = safe_file(root, record['image'], 'images/train')
        mask = safe_file(root, record['mask'], 'masks_mmseg/train')
        if image.stem != mask.stem:
            raise ValueError('Labeled image/mask names do not match')
        lpaths.append(image)
    for record in unlabeled:
        if set(record) != {'image'}:
            raise ValueError('Unlabeled records must contain only image references')
        upaths.append(safe_file(root, record['image'], 'images/train'))
    all_paths = lpaths + upaths
    if len(all_paths) != len(set(all_paths)):
        raise ValueError('Duplicate or overlapping L/U images')
    pool = {p.resolve() for p in (root / 'images/train').glob('*.png')}
    if set(all_paths) != pool:
        raise ValueError('L/U manifest does not cover exactly the train PNG pool')
    ratio = float(document['l_ratio'])
    if not 0 < ratio < 1 or len(labeled) != max(1, round(len(pool) * ratio)):
        raise ValueError('Labeled count does not match declared l_ratio')
    if expected_ratio is not None and abs(ratio - float(expected_ratio)) > 1e-9:
        raise ValueError(f'Split file l_ratio={ratio} differs from --label_ratio={expected_ratio}')
    return labeled, unlabeled, ratio


def load_metadata(root):
    rows = {}
    with (Path(root) / 'metadata.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                rows[row['chip']] = row
    return rows


def ca_city(meta_row):
    return str(meta_row.get('native_source_path', '')).replace('\\', '/').split('/')[0] or None


def adaptation_paths(root, domain):
    verify_processed(root, domain)
    document = read_json(Path(root) / 'adaptation_images.json')
    if document.get('domain') != domain or document.get('role') != 'adapt':
        raise ValueError('Wrong adaptation manifest domain/role')
    records = document['records']
    if not records or any(set(row) != {'image'} for row in records):
        raise ValueError('Adaptation records must contain images only; masks are forbidden')
    paths = [safe_file(root, row['image'], 'images/train') for row in records]
    pool = {p.resolve() for p in (Path(root) / 'images/train').glob('*.png')}
    if len(paths) != len(set(paths)) or set(paths) != pool:
        raise ValueError('Adaptation manifest must cover exactly the fixed train/adapt pool')
    return paths


def test_records(root, domain):
    """Fixed final-evaluation records. CA: split.csv test rows; CT/NY: test_samples.json."""
    verify_processed(root, domain)
    root = Path(root)
    if domain == 'CA':
        return split_records(root, 'test')
    manifest = read_json(root / 'test_samples.json')
    if manifest.get('domain') != domain or manifest.get('role') != 'test':
        raise ValueError('Wrong test manifest domain/role')
    records = []
    for row in manifest['records']:
        image = safe_file(root, row['image'], 'images/test')
        mask = safe_file(root, row['mask'], 'masks_mmseg/test')
        if mask.name != image.name:
            raise ValueError('Test image/mask pairing mismatch')
        records.append(dict(image=row['image'], mask=row['mask'], chip=image.name,
                            block=row.get('block') or image.stem, source_id=row.get('source_id') or image.stem))
    pool = {p.name for p in (root / 'images/test').glob('*.png')}
    if len(records) != len({r['chip'] for r in records}) or {r['chip'] for r in records} != pool:
        raise ValueError('Test manifest must match exactly the fixed test pool')
    return sorted(records, key=lambda r: r['chip'])


# --------------------------------------------------------------------------- run consistency
SOURCE_B_KEYS = ('seed', 'split_sha256', 'base_channels', 'img_size', 'batch_size', 'label_ratio',
                 'training_spec', 'norm_type', 'gn_groups', 'mode')


def check_source_b(b_config, current, ca_signature):
    """Continuation stages (B-continued, F, B-BN) must start from a matching experiment B run."""
    if b_config.get('experiment') != 'B' or b_config.get('method') != 'mean_teacher':
        raise ValueError('Initialization must be the selected checkpoint of experiment B')
    if b_config.get('data_signature') != ca_signature:
        raise ValueError('B initialization mismatch: CA data signature')
    for key in SOURCE_B_KEYS:
        if b_config.get(key) != current.get(key):
            raise ValueError(f'B initialization mismatch: {key} ({b_config.get(key)!r} != {current.get(key)!r})')


CONTROL_KEYS = ('init_checkpoint_sha256', 'seed', 'max_iters', 'batch_size', 'img_size', 'base_channels',
                'split_sha256', 'label_ratio', 'training_spec', 'optimizer_config', 'scheduler_config',
                'v2_training', 'fg_crop_prob', 'ema_decay', 'mode')


def check_control(control_run_dir, config):
    """F (and F-CT/F-NY) must match B-continued in initialization, budget and optimization."""
    path = Path(control_run_dir) / 'run_config.json'
    if not path.is_file():
        raise ValueError(f'Run B-continued first: {path} is missing')
    control = read_json(path)
    if control.get('experiment') != 'B_continued':
        raise ValueError('Expected a B-continued control run')
    for key in CONTROL_KEYS:
        if control.get(key) != config.get(key):
            raise ValueError(f'F/B-continued mismatch: {key}')
    if control.get('data_signature') != config['data_signature']:
        raise ValueError('F/B-continued CA data mismatch')
