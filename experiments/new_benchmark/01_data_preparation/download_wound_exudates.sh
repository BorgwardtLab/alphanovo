#!/bin/bash
#SBATCH --job-name=dl_wound_exudates
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

set -euo pipefail

WEBDAV_BASE="https://panoramaweb.org/_webdav/Panorama%20Public/2022/adKeller%20-%20SureQuant_biomarker_analysis/%40files/RawFiles/IS_PRM_SureQuant"
OUTPUT_DIR="/fs/pool/pool-mann-borgwardt/alphanovo/calibration_benchmark/data/wound_exudates/raw_data"

mkdir -p "$OUTPUT_DIR"

echo "Listing .raw files from PanoramaWeb..."
FILE_LIST=$(curl -s -u "guest:" -X PROPFIND "${WEBDAV_BASE}/" -H "Depth: 1" --max-time 60 \
    | python3 -c "
import sys, xml.etree.ElementTree as ET, urllib.parse
data = sys.stdin.read()
root = ET.fromstring(data)
ns = {'D': 'DAV:'}
for resp in root.findall('.//D:response', ns):
    href = resp.find('D:href', ns)
    if href is not None and href.text.endswith('.raw'):
        print(urllib.parse.unquote(href.text.split('/')[-1]))
")

TOTAL=$(echo "$FILE_LIST" | wc -l)
echo "Found $TOTAL .raw files"

COUNT=0
SKIPPED=0
for FNAME in $FILE_LIST; do
    DEST="${OUTPUT_DIR}/${FNAME}"
    if [ -f "$DEST" ]; then
        SKIPPED=$((SKIPPED + 1))
        continue
    fi
    COUNT=$((COUNT + 1))
    ENCODED=$(python3 -c "import urllib.parse; print(urllib.parse.quote('$FNAME'))")
    echo "[$COUNT/$TOTAL] Downloading $FNAME ..."
    curl -s -u "guest:" -o "$DEST" "${WEBDAV_BASE}/${ENCODED}" --max-time 600
done

echo "Done. Downloaded $COUNT files, skipped $SKIPPED already present."
