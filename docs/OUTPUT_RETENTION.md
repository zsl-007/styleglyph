# Output retention and cleanup

Generated PNG previews accumulate in `static/outputs/`. The cleanup helper
uses a conservative 30-day default and is dry-run only unless explicitly
enabled:

```bash
python -m scripts.cleanup_outputs --output-dir static/outputs --retention-days 30
python -m scripts.cleanup_outputs --output-dir static/outputs --retention-days 30 --apply
```

Only old files ending in `_sample.png` or `_generated_sample.png` are
eligible, and only when a matching `_audit.json` exists beside the image.
Audit JSON files are never removed by this helper. Orphan images, unknown
files, directories and symlinks are skipped. Back up the output directory
before applying retention in a deployment. This is an operator-run maintenance
command; it is not automatically scheduled by the web app.
