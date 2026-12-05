#!/usr/bin/env bash
# Paths that affect the built image. Keep in sync with Dockerfile and its build job.
set -euo pipefail
git diff --quiet "$1" "$2" -- src/ Dockerfile .dockerignore requirements.txt