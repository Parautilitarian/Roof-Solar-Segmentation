Collected code for experiments A–F and for statistics and figures

Organized on 2026-12-05.
The user confirmed that smoke tests for experiments A, B, C, D, E, and F were finished. This pass only arranged files. It did not rerun the TPU smoke test or formal training.

Directory
- Root: the seven experiment scripts A, B, B-continued, C, D, E, and F, plus the notebook for A.
- common/: shared training modules. The same-named modules in the ABC, DE, and F packages were confirmed to be byte-identical.
- analysis/: the current statistics, plotting, checkpoint evaluation, report generation, example config, tests, and dependency notes.
- tests/: the original pipeline tests.
- docs/: the original usage notes, repair records, experimental plan, and historical validation records for each package.
- PACKAGE_MANIFEST.json: per-file source and SHA-256.
- VALIDATION.json: checks from this organization pass.

Where each version came from
A, B, B-continued, and C use the packaged copy in experiments_BC_final/experiments_BC.
D and E use experiments_DE_smoke. F uses experiments_F_smoke.
The root also had older loose B and C scripts, so those copies were not used. Training files and shared dependencies were copied unchanged.
Historical test status in the original notes describes the state when those notes were written. Whether A–F smoke tests are finished follows the user's confirmation for this pass.

Statistics and figure code (2026-12-05)
analysis/ was fully replaced from generation_latest_F_20261205_065251_887067/report_poster_candidates.zip.
The replacement includes the full make_figures.py, checkpoint evaluation, report generation, tests, the dependency list, and README_REPORT_POSTER.md.
The old analysis/, old validation records, and the previous organization note were backed up to:
../code_review/report_poster/backup_before_analysis_replace_20261205/
Code was extracted from the ZIP unchanged. Checks from this pass are in VALIDATION.json. static_validation.json inside the package is the record from generation time.
Read analysis/README_REPORT_POSTER.md before using the analysis tools.

How to run
Run experiments from the directory that contains this file. Arguments are in the notes under docs/ABC, docs/DE, and docs/F.
The DE smoke launcher was renamed run_smoke_DE.sh. The F launcher was renamed run_smoke_F.sh.
Where an older note says bash run_smoke.sh, use the renamed launcher. Launchers stay in the root so the original relative paths still work.
setup_vm.sh and constraints_vm.txt keep their original contents.

Before statistics, copy analysis/analysis_config.example.json and set the data, result, and output paths.
Paths are resolved from the current working directory. Data, training outputs, and checkpoints are not in this code bundle.
Help:
  python analysis/collect_results.py --help
  python analysis/compute_statistics.py --help
Example, after real paths are set:
  python analysis/collect_results.py --config analysis/analysis_config.example.json
  python analysis/compute_statistics.py --config analysis/analysis_config.example.json

Checks in this pass: every Python file in the new package passed a syntax check, and the ZIP contents match byte for byte. --help passed for collect_results, compute_statistics, and evaluate_checkpoints. Plotting, the report entry point, and the tests exited abnormally in the local Python environment (exit code 3228369023) and were not run to completion. The import diagnosis is in VALIDATION.json. The new package was not edited.
