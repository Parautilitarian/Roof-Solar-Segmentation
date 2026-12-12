# The data folder: how the solar PV segmentation data are processed and unified

The English experimental plan is [`docs/plans/Final_Experimental_Plan_UNet_SemiSupervised_and_NC_CrossDomain_Evaluation.txt`](../docs/plans/Final_Experimental_Plan_UNet_SemiSupervised_and_NC_CrossDomain_Evaluation.txt). The revised plan used by the training code is [`experiments/docs/Final_Experimental_Plan_UNet_SemiSupervised_CT_NY_Revised.txt`](../experiments/docs/Final_Experimental_Plan_UNet_SemiSupervised_CT_NY_Revised.txt).

This folder holds the data for binary semantic segmentation of solar photovoltaic (PV) arrays: raw inputs from three regions and the converted outputs. There are two classes only: background `0` and solar PV array `1`. The conversion notebooks live in [`notebooks/`](../notebooks/).

| Domain | Role | Raw folder | Notebook | Output folder |
|---|---|---|---|---|
| CA (California) | Source: supervised, semi-supervised, validation, test | `CA/` | `../notebooks/data_preparation_CA.ipynb` | `processed/CA/` |
| CT (Connecticut) | Target: unsupervised adaptation + fixed test | `CT/` | `../notebooks/data_preparation_CT.ipynb` | `processed/CT/` |
| NY (New York) | Target: unsupervised adaptation + fixed test | `NY/` | `../notebooks/data_preparation_NY.ipynb` | `processed/NY/` |

---

## 1. Folder layout

```
data/
├── README.md
├── CA/                         raw California annotations (read-only)
├── CT/                         raw Connecticut Figshare bundle (read-only)
├── NY/                         raw New York imagery, when present (read-only)
├── NC/                         North Carolina building-footprint zips (Section 8)
├── processed/
│   ├── CA/  CT/  NY/           protocol outputs; unpack from archives/ (below)
│   └── ct_solar/               earlier Figshare train/val export, not the protocol split
├── processed_smoke/<DOMAIN>/   smoke-test outputs (small sample, isolated from full outputs)
├── archives/
│   ├── processed_CA-001.tar        unpacks to processed/CA/
│   └── processed_CT_NY-002.tar     unpacks to processed/CT/ and processed/NY/
└── ca_unannotated_review/      review images for unannotated CA tiles (Section 4.1; safe to delete)
```

What is actually in this checkout:

- `CA/` has the polygon annotations only. The GeoTIFF tiles are not included.
- `CT/` has the Figshare zip, tile assignments, and boundary GeoJSON.
- `NY/` has no raw imagery. See `NY/README.md`.
- `NC/` has the Durham, Wake, and Mecklenburg building zips. They are not part of the PV pipeline.
- `processed/ct_solar/` is the earlier export written by `notebooks/code_generation_by_api.ipynb` (publisher train/val split, 57/30). Training uses `processed/CT/` instead.
- The protocol sets `processed/CA`, `processed/CT`, and `processed/NY` are packed in `archives/`. From the repository root:

```bash
tar -xf data/archives/processed_CA-001.tar
tar -xf data/archives/processed_CT_NY-002.tar
```

---

## 2. Raw data

### 2.1 CA (California)

Source: Bradbury et al. (2016), *Distributed solar photovoltaic array location and extent dataset for remote sensing object identification*, Scientific Data 3:160106.

- 601 GeoTIFF orthoimages: Fresno 412, Stockton 94, Oxnard 75, Modesto 20.
- Fresno, Stockton, Modesto: 5000×5000 px at 0.3 m, in NAD83 / UTM 11N (EPSG:26911, Fresno) or 10N (EPSG:26910).
- Oxnard: 6000×4000 px at 1 ft (0.3048 m), in California State Plane zone 5 (feet).
- 600 tiles are 3-band RGB and one (`11ska385725`) is RGBA; all are uint8 with no nodata value.
- Annotations: 19,433 polygons on 463 images. Files: `polygonDataExceptVertices.csv` (attributes, 19,435 rows), `polygonVertices_PixelCoordinates.csv` (vertices in pixel coordinates), `polygonVertices_LatitudeLongitude.csv` (vertices in latitude/longitude), `SolarArrayPolygons.geojson`, and `SolarArrayPolygons.json`.
- The `datum` column of the attribute table is `NAD83` for every row, so the geographic coordinates are NAD83, not WGS84.

### 2.2 CT (Connecticut)

- 87 image/mask pairs: `<tile>.jpg` (RGB, 2541×2541, about 0.3 m) and a matching single-channel mask `<tile>.png`.
- `tile_assignments.csv`: the original split, 57 `train` and 30 `valid` tiles; `valid` tiles also carry a density stratum `density_split` (low 8, med 14, high 8).
- `ct_labeled_tile_boundaries_gcs.geojson`: geographic tile boundaries, used for the spatial isolation check.

### 2.3 NY (New York)

- 667 JPEG 2000 orthoimages (`.jp2`) with georeferencing sidecars `.j2w`, `.tab`, `.aux`. According to `readme18.txt` and the `.tab` files, these are 2018 four-band images (R, G, B, NIR) of the Queens borough of New York City, 5000×5000 px at 0.5 ft (about 0.15 m), in NAD83 New York Long Island State Plane (feet).
- `mask/`: 667 mask PNGs (palette mode).
- `json/`: 667 LabelMe annotation files (`shapes`, `imageWidth`, `imageHeight`); 197 of them contain no polygon.
- `shapefile/`: the label polygons (`NYQ18-labels.*`) plus auxiliary layers such as tax lots and streets.

---

## 3. The unified output format

All three domains follow the same contract after conversion (`SCHEMA_VERSION = 1.0.0`), so training code can read any domain with the same logic.

### 3.1 Folders and file names

```
processed/<DOMAIN>/
├── images/{train,val,test}/<DOMAIN>_<source_id>.png       uint8 RGB
├── masks_mmseg/{train,val,test}/<DOMAIN>_<source_id>.png  uint8 single channel, values {0, 1} only
├── split.csv
├── pv_dataset.json
├── metadata.jsonl
├── stats.json
├── semi_splits.json            CA only
├── adaptation_images.json      CT and NY only
└── test_samples.json           CT and NY only
```

- **Every file name carries a domain prefix** (`CA_`, `CT_`, `NY_`), so names never collide across domains. An image and its mask share the same name in `images/` and `masks_mmseg/`.
- **Images become 8-bit RGB PNGs:** CA GeoTIFF, CT JPG and NY JP2 are all converted to PNG. When a file has more than three bands, R, G and B are selected from the band descriptions (ColorInterp) and alpha or NIR is dropped; band order is never guessed.
- **Masks become single-channel uint8 PNGs with values 0 and 1 only:**
  - raw masks in `{0, 255}` or `{0, 1}` are mapped explicitly after verification (`255→1` or `1→1`);
  - any other value raises an error; a blanket "nonzero means 1" rule is never used;
  - CA has no raster masks, so its masks are rasterized from the polygons.
- **Everything is brought to about 0.3 m:** CA (0.3 m; Oxnard 0.3048 m) and CT (about 0.3 m) keep their native resolution; NY, natively 0.5 ft (about 0.15 m), is always downsampled by a factor of 2 to 0.3048 m (5000×5000 becomes 2500×2500), so the three states are compared at the same scale (see Section 4.3). Apart from that nothing is resized, resampled or cropped: by default `ENABLE_CROPPING = False`, and optional cropping (`CROP_SIZE`, `CROP_STRIDE`) must be switched on explicitly.

### 3.2 Splits and roles

| Physical folder | CA | CT | NY |
|---|---|---|---|
| `train/` | training (`role=train`) | adaptation (`role=adapt`); masks not used for adaptation | adaptation (`role=adapt`); masks not used for adaptation |
| `val/` | validation | empty | empty |
| `test/` | test | test (the original `valid` tiles) | test |

- **Target-domain `val/` is intentionally empty:** target test tiles are never reused for validation or tuning.
- **Target-domain `train/` masks are still exported:** adaptation reads `adaptation_images.json`, whose records contain image paths only, never mask paths.

### 3.3 Manifest files

| File | Content |
|---|---|
| `split.csv` | One row per sample with fixed columns `chip,split,block,domain,role,source_id,image,mask,original_split` (relative POSIX paths). `block` is the spatial block ID; samples of one block always stay in one split. |
| `pv_dataset.json` | `task = "solar_pv_array_segmentation"`, `classes = ["background", "solar_pv_array"]`, and a nonempty `label_source`. `pv_data.require_pv_dataset()` in the experiment code checks these fields. |
| `metadata.jsonl` | Per-sample provenance: source file, CRS and affine transform, selected bands, and so on; CT and NY also record the mask value mapping. |
| `stats.json` | Sample counts, foreground pixel ratios, audit results, the configuration snapshot and `CONFIG_HASH` of the run, and SHA-256 digests of the other manifest files. |
| `semi_splits.json` (CA) | Semi-supervised partitions: `l_ratio = 0.2`, seeds 42, 43, 44. Labeled records contain `image` and `mask`; unlabeled records contain `image` only, so the unlabeled branch can never reach a mask. |
| `adaptation_images.json` (CT, NY) | `{"domain": ..., "role": "adapt", "records": [{"image": "images/train/..."}]}`, images only. |
| `test_samples.json` (CT, NY) | Fixed test image/mask pairs with provenance. |

Every output is written to a temporary file and then renamed atomically; `stats.json` and `metadata.jsonl` are written only after a whole run succeeds.

---

## 4. How each domain is converted

### 4.1 CA

1. **Inventory and headers:** find every TIF recursively, reject duplicate names across city folders, and read size, bands, dtype, CRS, affine transform and nodata tile by tile without loading pixels.
2. **Parse annotations:**
   - vertices are read according to `number_vertices`;
   - the pixel CSV sometimes omits the closing vertex of a ring; it is restored only when the paired geographic ring proves the convention (5,538 restorations), and any other missing vertex raises an error.
3. **Coordinate check:**
   - the latitude/longitude vertices are projected as **NAD83 (EPSG:4269)** into each image's own CRS and compared with the pixel vertices. The code first assumed WGS84 (EPSG:4326), which made pyproj apply a datum shift of about 1 m and produced a median residual of 3.24 px; with NAD83 the residual is about 0.3 px.
   - An independent check over all four cities gives median residuals of 0.26 to 0.35 px and a 95th percentile of about 0.5 px. There is no x/y swap and no one-pixel offset, so `PIXEL_OFFSET_XY = (0, 0)`.
4. **Coordinate source:** `COORDINATE_SOURCE = "pixel_csv"`, i.e. masks are drawn directly from the pixel coordinates.
   - 17 polygons extend slightly past the image border: 16 by 1 to 4.5 px and one by 30.5 px, with 72% to 99.8% of their area inside the image. They are arrays that straddle tile edges, and rasterization clips the outside part automatically.
   - Polygons 8722 and 11251 exist only as attribute rows with zero area and appear in neither vertex file nor the GeoJSON; they are skipped as empty records.
5. **Unannotated tiles:** 138 TIFs have no row in the attribute table (Fresno 102, Oxnard 25, Stockton 9, Modesto 2). This run sets `UNANNOTATED_IMAGE_POLICY = "exclude"`, so all of them are excluded and 463 images are converted.
   - Reason: most of these tiles are farmland, rangeland or open water, but about 15 are built-up. In one of them, Stockton `10sfg495985`, a large unlabeled PV array is visible at native resolution, so "no annotation" does not mean "confirmed to contain no PV".
   - The review images are in `ca_unannotated_review/`.
6. **Bands and pixels:** RGB is selected from ColorInterp (alpha is dropped for the RGBA tile), and invalid pixels are checked tile by tile. All images are uint8, so no value-range conversion is needed.
7. **Rasterization:** polygons are burned into `{0, 1}` masks on the native grid with `all_touched = False`; polygons with holes are supported.
8. **Spatial split:**
   - in NAD83 / California Albers (EPSG:3310, meters), tiles within 50 m of each other are joined into spatial blocks, and each block goes to one split as a whole. Target ratios are train 70%, val 15%, test 15%, seed 42.
   - Because each city's tiles form a continuous mosaic, neighboring tiles merge into large blocks, so the split is in practice close to a split by city or large area. The final membership of each split is given by `split.csv` and `stats.json`.
9. **Semi-supervised partitions:** for each of seeds 42, 43 and 44, `max(1, round(N × 0.2))` training images are drawn at random as the labeled set and the rest form the unlabeled set; the result is written to `semi_splits.json`.
10. **Export and validation:** after the PNGs and manifests are written, everything is read back and checked: files match `split.csv` one to one, masks contain only 0 and 1, image and mask sizes agree, and the labeled and unlabeled sets are disjoint.

### 4.2 CT

1. **Pairing:** JPGs and PNGs are paired by name; images must be RGB uint8 and exactly the same size as their masks.
2. **Mask values:** all mask values and modes are inventoried. Only `{0, 255}` or `{0, 1}` is accepted and mapped to `{0, 1}` as verified; any other value raises an error.
3. **Original split kept:** nothing is reshuffled. `train` becomes the adaptation set (`train/`, `role=adapt`), `valid` becomes the test set (`test/`, `role=test`), and `val/` stays empty.
4. **Spatial check:** using the boundary GeoJSON in NAD83 / UTM 18N (EPSG:26918), the adaptation and test tiles are checked for overlap or for being closer than 50 m. On a conflict the run stops by default (`SPATIAL_CONFLICT_POLICY = "require_explicit"`) and asks for an explicit decision instead of silently changing the split.
   - **Result of this check:** three adaptation tiles touch test tiles in four pairs. No pair overlaps in area and no imagery is duplicated; the tiles only share an edge or a corner:

     | Adaptation tile | Adjacent test tile | Relation |
     |---|---|---|
     | `795585_ne` | `795585_se` (density med) | shared edge |
     | `875635_ne` | `880635_sw` (density high) | shared corner |
     | `935665_ne` | `935665_se` (density med) | shared edge |
     | `935665_ne` | `940665_sw` (density med) | shared corner |

     Apart from these four pairs, no adaptation tile is within 50 m of a test tile.
   - **Decision:** `SPATIAL_CONFLICT_POLICY = "exclude_adapt_conflicts"`, which excludes the three adaptation tiles `795585_ne`, `875635_ne` and `935665_ne`.
     - The adaptation set goes from 57 to 54 tiles; the 30 test tiles and their density strata (low 8, med 14, high 8) stay unchanged; the excluded tiles and the reason are recorded in `stats.json`.
     - Reason: the test set becomes fully separated in space from the adaptation set, so no PV array straddling a tile edge appears on both sides, consistent with the 50 m isolation rule used for CA and NY; adaptation uses images only, so losing three tiles (about 5%) has little effect.
5. **Export:** PNGs, `adaptation_images.json`, `test_samples.json` and the other manifests are written and validated; CT has no `semi_splits.json`.

### 4.3 NY

1. **Reading and georeferencing:** JP2 headers and sidecars are read (rasterio/GDAL with a JPEG 2000 driver is required), and the sizes in the image, the mask and the JSON must match exactly; a mismatch raises an error and nothing is resized.
   - **Result of this inspection:** all 667 image/mask/JSON triples are paired, with no missing, unreadable or size-mismatched files; the CRS is EPSG:6539 (NAD83(2011) / New York Long Island, US survey feet); every image is 4-band uint8.
   - With conda-forge GDAL, the JPEG 2000 driver is a separate plugin package, `libgdal-jp2openjpeg`; install it and restart the kernel for it to take effect.
2. **Band selection:** R, G and B are selected explicitly from the four bands (`NY_RGB_BANDS`), so NIR is never taken for red.
   - **Decision:** `NY_RGB_BANDS = (1, 2, 3)`.
   - Basis: `readme18.txt` states that this 4-band imagery shows natural color with bands 1, 2, 3 and color infrared with bands 4, 1, 2, so band 4 is NIR. For 156 tiles GDAL reports the band labels `(red, green, blue, undefined)`, which agrees; the other 511 tiles simply carry no band labels (all `undefined`).
   - Band 4 is labeled `undefined`, not `alpha`, so it is never treated as a transparency channel when valid pixels are determined.
3. **Mask and annotation checks:**
   - mask values must again be `{0, 255}` or `{0, 1}`;
   - each mask is compared with its LabelMe JSON. A mask with foreground but a JSON without polygons, a JSON with polygons but an empty mask, or a missing JSON is handled according to `NY_JSON_MASK_CONFLICT_POLICY`;
   - whether an empty mask counts as a confirmed negative is decided by `NY_EMPTY_MASK_POLICY` and is never assumed.
   - **Result of this inspection:** mask values are `{0, 255}`, mapped as `{0: 0, 255: 1}`; there are no mask/JSON conflicts and no missing JSON files. 197 of the 667 masks contain no PV pixel, and their JSON files contain no polygon. Checked against the label source `shapefile/NYQ18-labels.shp`: all 14,064 label polygons fall inside the 667 tiles, every one of the 470 non-empty tiles has labels, none of the 197 empty tiles has any, and the JSON polygon counts closely match the shapefile.
   - **Decision:** `NY_EMPTY_MASK_POLICY = "confirmed_negative"`; all 197 empty-mask tiles are kept as PV-free negatives with all-zero masks.
     - Basis: every empty tile has its own mask and JSON annotation file, and both agree with the label shapefile, so no labels were dropped from the masks. This differs from CA, where the 138 unannotated images had no record at all in the annotation table and were therefore excluded.
     - Limitation: this consistency shows that the masks faithfully reflect the label source; it does not prove that each of these tiles was reviewed and truly contains no PV. No visual spot check of the 197 tiles was done.
     - Effect: adaptation reads images only and is unaffected; on empty tiles that land in the test set, every predicted PV pixel counts as a false positive, so any unlabeled PV there would lower the NY test scores. The number of empty masks per split is recorded in `empty_mask_counts_by_role` in `stats.json`.
4. **Resolution harmonization (always applied, no switch):** every tile is downsampled to about 0.3 m before export.
   - The pixel size in meters is derived from the CRS (or, when the CRS is missing, from the units in the `.tab` file). It should be 0.1524 m (0.5 US survey ft), which gives an integer factor of 2 and an output of 0.3048 m. A tile that cannot get within 5% of 0.3 m with an integer factor, has non-square pixels, or has a size not divisible by the factor raises an error instead of being handled silently.
   - Images: the mean of each 2×2 block, rounded.
   - Masks: a 2×2 block becomes 1 when more than half of its pixels (3 or 4) are PV; an exact tie (2 of 4) alternates between 1 and 0 in a checkerboard pattern so that the total PV area is preserved. On the three most densely annotated tiles the PV area ratio after/before is 0.998 to 0.999; counting a tie as PV would inflate the area by 5% to 8%.
   - Validity: an output pixel is valid only if all four of its source pixels are valid.
   - The inspection prints the downsampling plan for every tile and shows sample overlays before and after downsampling; `metadata.jsonl` records the native size, native and output resolution and the factor; `stats.json` records the total PV area before and after; the post-export validation checks every PNG size and output resolution.
5. **Spatial split (west/east, fixed method):** the 667 NY tiles cover all of Queens and touch one another, so joining tiles within 50 m merges them into a single block and cannot separate adaptation from test. Instead:
   - Tiles are indexed by column in the native CRS (EPSG:6539, 2500 ft or 762 m per tile) and cut at the median column: the west part becomes the adaptation set (`train/`, block `NY_REGION_WEST`) and the east part the test set (`test/`, block `NY_REGION_EAST`). The cut position follows `SPLIT_RATIOS` (50% each) and does not depend on a random seed; the method is recorded as `NY_SPLIT_METHOD`.
   - Guard band: in EPSG:26918, every adaptation tile closer than 50 m to a test tile (the column touching the test region, including tiles that only touch at a corner) is excluded with the reason "guard band", recorded in `excluded_sources` in `stats.json`, and the split summary is written to `spatial_split`. The remaining adaptation tiles are at least one tile width (762 m) away from the test region.
   - **Result:** 336 test tiles, 297 adaptation tiles kept, 34 guard-band tiles excluded, 667 in total. Based on the label shapefile, the test set and the kept adaptation set hold 47% and 48% of the total PV area, with 24% and 36% empty tiles respectively. The spatial audit passes, with a minimum distance of 762 m between the two sides.
   - **Why west/east:** the south (around JFK airport and Jamaica Bay) is almost entirely empty tiles, so a north/south cut would concentrate empty tiles on one side; alternating vertical stripes are more even but lose about 80 tiles to guard bands. The options compared:

     | Cut | Test | Adaptation (kept) | Guard band | PV area share test/adapt | Empty tile share test/adapt |
     |---|---|---|---|---|---|
     | **West adaptation, east test (chosen)** | 336 | 297 | 34 | 47% / 48% | 24% / 36% |
     | East adaptation, west test | 331 | 303 | 33 | 53% / 43% | 35% / 24% |
     | North adaptation, south test | 353 | 289 | 25 | 44% / 45% | 38% / 21% |
     | South adaptation, north test | 314 | 328 | 25 | 56% / 39% | 20% / 40% |
     | Four alternating vertical stripes | 355 | 229 | 83 | 49% / 42% | 25% / 34% |

   - If reliable geographic metadata are missing, an explicit `SPLIT_OVERRIDE_PATH` is required; when that file is given, its split is used instead of the automatic one. The split uses geographic footprints and is not affected by downsampling.
6. **Export:** as for CT.

---

## 5. How to run

**Dependencies:** numpy, pillow, pandas, rasterio, shapely, pyproj, matplotlib. NY needs rasterio with a JPEG 2000 driver; conda-forge is recommended:

```bash
conda install -c conda-forge numpy pillow pandas rasterio shapely pyproj matplotlib openjpeg
```

torch, mmseg and TPU libraries are not needed.

The domain notebooks are `notebooks/data_preparation_CA.ipynb`, `notebooks/data_preparation_CT.ipynb`, and `notebooks/data_preparation_NY.ipynb`. They locate this folder by walking up from the working directory until they find `data/CA`, `data/CT`, and `data/NY`. A separate cross-domain audit notebook is not in this checkout.

**Run every domain notebook in this order:**

1. **Read-only inspection:** `RUN_INSPECT = True`, with both the smoke and full switches set to `False`. Review the inventory, the coordinate check, the overlay previews and the spatial split audit; for NY also review the resolution harmonization plan, which should read 0.1524 m × 2 = 0.3048 m for every tile.
2. **Decide policies:** set an explicit policy for every issue the inspection flags. A policy left at `require_explicit` stops the run, for example for unannotated tiles, invalid pixels, non-uint8 data, spatial conflicts or empty masks.
3. **Smoke test:** `RUN_SMOKE_PREPARATION = True` writes a small sample to `processed_smoke/<DOMAIN>`; check the outputs and the validation summary.
4. **Full conversion:** `RUN_FULL_PREPARATION = True` writes `processed/<DOMAIN>`. A non-empty output folder is refused by default (`ALLOW_OVERWRITE = False`) so that partial or differently configured runs never mix; set it to `True` explicitly to rerun.
5. **Cross-domain audit:** check format, manifest hashes, name prefixes, and split isolation across the three `processed/<DOMAIN>` folders. The notebook that used to do this in one step is not in this checkout.

After editing the configuration cell, run that cell again before running the later cells in order; the configuration snapshot and `CONFIG_HASH` are created there.

**Runtime reference:** for CA, most of the time per 5000×5000 image goes into writing the RGB PNG (about 5 s). Converting all 463 images takes about 45 minutes to 1 hour and produces about 20 GB.

---

## 6. Principles

- **Raw data are read-only:** an output folder may not lie inside a raw folder.
- **Fail instead of guessing:** coordinate conventions, band order, mask values, unannotated tiles, invalid pixels, spatial conflicts and similar issues all require an explicit policy, which is recorded in the configuration snapshot in `stats.json`.
- **Geometry is changed only on purpose:** the only rescaling is the fixed factor-2 downsampling of NY, whose factor, rules and resolutions are recorded in `metadata.jsonl` and `stats.json`; nothing else is resized or resampled, and size mismatches between image, mask and annotation raise an error.
- **No leakage:**
  - spatially adjacent tiles never cross splits;
  - neither the semi-supervised unlabeled branch nor target-domain adaptation receives mask paths;
  - target-domain test data are never used for validation or tuning.
- **Traceability:** every output sample can be traced back to its source file through `split.csv` and `metadata.jsonl`, and every manifest has a recorded SHA-256 digest.

---

## 7. Status and caveats

The finished protocol sets are packed in `archives/` and unpack to `processed/CA`, `processed/CT`, and `processed/NY`. The configuration actually used is the one recorded in each domain's `stats.json`.

- **CT:** the spatial conflict policy is decided (Section 4.2: three adaptation tiles excluded).
- **NY:** every tile is downsampled by 2 to 0.3048 m; the band choice is `(1, 2, 3)`, the empty-mask policy is `confirmed_negative`, and the spatial split is west adaptation, east test (336 test, 297 adaptation, 34 guard-band tiles excluded). See Section 4.3.
- **Resolutions are harmonized:** CA is 0.3 m (Oxnard 0.3048 m), CT about 0.3 m, and NY 0.3048 m after downsampling, all within 2% of each other. Cross-domain differences therefore come mainly from region, building types and imagery source rather than from scale.
- **Large images:** a CA image is 5000×5000 and its PNG is about 45 MB; NY is 2500×2500 after downsampling, about a quarter of the data per image; CT is 2541×2541. If training decodes a whole image for every 512 crop, data loading becomes slow. Random cropping in the training code is recommended, decoding each image once for several crops and loading with several worker processes; keeping whole images in the prepared data also lets evaluation run sliding-window prediction on full images.
- **Training code needs adapting:** target domains have no `val/` and no `semi_splits.json`, so target loaders should read `adaptation_images.json` and `test_samples.json` directly.

---

## 8. Other data in this folder (building segmentation)

`NC/` holds the North Carolina building-footprint archives from the earlier U-Net building segmentation experiments (`Durham_2021_Buildings.zip`, `Wake_2021_Buildings.zip`, `Mecklenburg_2023_Buildings.zip`). They were produced by other scripts and are not part of the PV pipeline above. An extracted copy, when present, belongs in `analysis_local/nc/` and is not in this checkout:

- NC OneMap 0.3 m imagery combined with North Carolina statewide building footprints;
- 180 tiles of 650×650 split by city: Raleigh 72 for train, Durham 36 for val, Charlotte 72 for test;
- the same `images/{train,val,test}` and `masks_mmseg/{train,val,test}` (values 0 and 1) layout, plus `masks/` (original values 0 and 255), `overlays/`, `split.csv` and `stats.json`.

The SpaceNet Las Vegas data used by the same experiments (`spacenet_vegas_processed.tar.gz`, not currently in this folder) use the same `images/`, `masks_mmseg/` (0 and 1), `split.csv`, `semi_splits.json` structure. The PV format above extends that structure, so `LabeledSegDataset` and `read_semi_split` in the experiment code can read the CA output directly.
