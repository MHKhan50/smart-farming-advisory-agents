#!/bin/bash
# Re-upload only the demo's page and script to the Space.
cd "$(dirname "$0")/.." && python3 -c "from huggingface_hub import HfApi; a=HfApi(); [a.upload_file(path_or_fileobj='demo/'+f, path_in_repo=f, repo_id='MHkhan50/leaf-check', repo_type='space', commit_message='Capitalise class names') for f in ('app.js','index.html')]" && echo updated
