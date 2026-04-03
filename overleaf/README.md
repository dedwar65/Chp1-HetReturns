Use `scripts/export_overleaf_bundle.py` to create a clean Overleaf upload folder.

Examples:

```bash
python3 scripts/export_overleaf_bundle.py Chp1.tex
python3 scripts/export_overleaf_bundle.py Chp2.tex
python3 scripts/export_overleaf_bundle.py Chp1.tex --no-zip
```

By default this writes to `overleaf/<main-file-stem>/` and also creates
`overleaf/<main-file-stem>.zip`, which is ready to upload to Overleaf.

The exporter copies only the local project files needed by the chosen main
`.tex` file, preserves the directory structure expected by LaTeX, and writes a
`Files.txt` file in the exported folder.
