"""Rasterize georeferenced PV polygons onto original RGB TIFFs, then chip.

Cities are assigned to splits BEFORE tiling. All negative chips are retained.
Requires complete annotation coverage for each listed input TIFF.
"""
import argparse
import csv
import json
from pathlib import Path

from pv_data import TASK, sha256


def load_sources(path):
    path = Path(path).resolve()
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError('Empty source manifest')
    cities, paths = {}, set()
    for row in rows:
        if row['split'] not in {'train', 'val', 'test'}:
            raise ValueError('split must be train, val or test')
        city = row['city'].strip().lower()
        if city in cities and cities[city] != row['split']:
            raise ValueError('A city must belong to only one split')
        cities[city] = row['split']
        p = (path.parent / row['image']).resolve()
        if p in paths or not p.is_file():
            raise ValueError(f'Duplicate or missing TIFF: {p}')
        if row.get('annotation_coverage') != 'complete':
            raise ValueError('Each source needs annotation_coverage=complete; unannotated is not negative')
        paths.add(p)
        row['path'] = p
        row['city'] = city
    if {r['split'] for r in rows} != {'train', 'val', 'test'}:
        raise ValueError('Provide train, val and test cities')
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sources_csv', required=True)
    p.add_argument('--polygons', required=True, help='Version 4 SolarArrayPolygons.geojson')
    p.add_argument('--polygon_crs', default='EPSG:4326', help='Explicit annotation CRS; check GeoJSON metadata')
    p.add_argument('--output', required=True)
    p.add_argument('--chip_size', type=int, default=512)
    args = p.parse_args(argv)
    if args.chip_size < 16:
        raise ValueError('chip_size must be >=16')
    rows = load_sources(args.sources_csv)
    import numpy as np
    from PIL import Image
    import rasterio
    from rasterio.features import rasterize, bounds as geometry_bounds
    from rasterio.warp import transform_geom
    from rasterio.crs import CRS
    from rasterio.windows import Window

    doc = json.loads(Path(args.polygons).read_text(encoding='utf-8-sig'))
    if doc.get('type') != 'FeatureCollection' or not doc.get('features'):
        raise ValueError('Expected nonempty GeoJSON FeatureCollection')
    declared = doc.get('crs', {}).get('properties', {}).get('name')
    if declared and CRS.from_user_input(declared) != CRS.from_user_input(args.polygon_crs):
        raise ValueError('GeoJSON CRS differs from --polygon_crs')
    geometries = [f['geometry'] for f in doc['features']]
    if any(g is None or g['type'] not in {'Polygon', 'MultiPolygon'} for g in geometries):
        raise ValueError('PV annotations must be Polygon or MultiPolygon')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    manifest, total_positive, crs_cache = [], {}, {}
    for row in rows:
        with rasterio.open(row['path']) as src:
            if src.crs is None or src.count < 3 or any(d != 'uint8' for d in src.dtypes[:3]):
                raise ValueError(f'Requires georeferenced uint8 RGB TIFF: {row["path"]}')
            if not src.crs.is_projected or src.crs.linear_units != 'metre':
                raise ValueError('Source TIFF must use a projected metre CRS for area; reproject explicitly first')
            key = src.crs.to_string()
            if key not in crs_cache:
                transformed = [transform_geom(args.polygon_crs, src.crs, g) for g in geometries]
                crs_cache[key] = [(g, geometry_bounds(g)) for g in transformed]
            left, bottom, right, top = src.bounds
            selected = [g for g, b in crs_cache[key]
                        if b[0] < right and b[2] > left and b[1] < top and b[3] > bottom]
            mask = (rasterize(((g, 1) for g in selected), out_shape=(src.height, src.width),
                             transform=src.transform, fill=0, dtype='uint8', all_touched=False)
                    if selected else np.zeros((src.height, src.width), dtype='uint8'))
            split = row['split']
            image_dir, mask_dir = out/'images'/split, out/'masks_mmseg'/split
            image_dir.mkdir(parents=True, exist_ok=True)
            mask_dir.mkdir(parents=True, exist_ok=True)
            pixel_area = abs(src.transform.a * src.transform.e - src.transform.b * src.transform.d)
            source_hash = sha256(row['path'])
            total_positive[split] = total_positive.get(split, 0) + int(mask.sum())
            for y in range(0, src.height, args.chip_size):
                for x in range(0, src.width, args.chip_size):
                    w, h = min(args.chip_size, src.width-x), min(args.chip_size, src.height-y)
                    window = Window(x, y, w, h)
                    if not (src.read_masks([1, 2, 3], window=window) > 0).all():
                        raise ValueError('Nodata found: explicitly exclude/handle nodata before preparing PV labels')
                    rgb = src.read([1, 2, 3], window=window).transpose(1, 2, 0)
                    name = f'{row["city"]}_{source_hash[:16]}_r{y}_c{x}.png'
                    Image.fromarray(rgb).save(image_dir/name)
                    Image.fromarray(mask[y:y+h, x:x+w]).save(mask_dir/name)
                    manifest.append(dict(chip=name, split=split, city=row['city'], block=source_hash,
                                         source_image=row['path'].name, source_sha256=source_hash,
                                         x=x, y=y, width=w, height=h, pixel_area_m2=pixel_area,
                                         pv_pixels=int(mask[y:y+h, x:x+w].sum())))
            print(f'{row["path"].name}: {int(mask.sum())} PV pixels', flush=True)
    if any(total_positive.get(s, 0) == 0 for s in ['train', 'val', 'test']):
        raise ValueError('A split has no rasterized PV pixels: check CRS/alignment/annotation coverage')
    with (out/'split.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0]))
        writer.writeheader(); writer.writerows(manifest)
    meta = dict(task=TASK, classes=['background', 'solar_pv_array'],
                label_source='Bradbury et al., Figshare 3385780 version 4; PV array polygons',
                annotation_sha256=sha256(args.polygons), source_manifest_sha256=sha256(args.sources_csv),
                polygon_crs=args.polygon_crs, split_policy='disjoint cities, non-overlapping chips',
                pixel_area_source='TIFF projected-metre affine determinant',
                source_images=[dict(image=str(r['path']), city=r['city'], split=r['split']) for r in rows],
                positive_pixels=total_positive, arguments=vars(args))
    (out/'pv_dataset.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(f'Prepared {len(manifest)} chips in {out}')


if __name__ == '__main__':
    main()
