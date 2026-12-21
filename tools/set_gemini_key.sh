#!/bin/sh
# Gives the online app (Cloud Run) the Gemini key from the gitignored .env file.
# Run from anywhere:  sh tools/set_gemini_key.sh
# The key is read here and passed to gcloud; it is never printed.
set -e
cd "$(dirname "$0")/.."
KEY=$(grep '^GEMINI_API_KEY=' .env | cut -d= -f2- | tr -d '[:space:]"'"'")
if [ -z "$KEY" ]; then
	echo "No GEMINI_API_KEY in .env" >&2
	exit 1
fi
/opt/homebrew/share/google-cloud-sdk/bin/gcloud run services update friday-puzzles \
	--project nums-and-letters-011fb9 --region europe-west1 \
	--update-env-vars "GEMINI_API_KEY=$KEY" --quiet
echo "Done: the online app has the key (${#KEY} characters)."
