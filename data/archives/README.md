# Prepared-data archives

Unpack from the repository root so the paths inside the archives land on `data/processed/`:

```bash
tar -xf data/archives/processed_CA-001.tar
tar -xf data/archives/processed_CT_NY-002.tar
```

- `processed_CA-001.tar` restores `data/processed/CA/`.
- `processed_CT_NY-002.tar` restores `data/processed/CT/` and `data/processed/NY/`.

`data/processed/ct_solar/` is not in these archives. It is the earlier Figshare train/val export.
