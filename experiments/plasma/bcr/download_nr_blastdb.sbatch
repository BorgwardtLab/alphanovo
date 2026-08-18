#!/bin/bash
# Download a versioned snapshot of the NCBI nr protein BLAST database into the
# shared pool, named by nr's own build date so multiple versions coexist. Resumes
# safely (update_blastdb.pl skips up-to-date volumes and verifies MD5s).
#SBATCH --job-name=nr_download
#SBATCH --partition=p.hpcl8
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=42-00:00:00
#SBATCH --output=/fs/pool/pool-mlsb/blastdb/nr/nr_download_%j.out
#SBATCH --error=/fs/pool/pool-mlsb/blastdb/nr/nr_download_%j.err

set -euo pipefail

ROOT=/fs/pool/pool-mlsb/blastdb/nr
BLAST_BIN=/fs/pool/pool-cox-modules-software/ncbi_blast/2.16.0/bin
export PATH="$BLAST_BIN:$PATH"

mkdir -p "$ROOT"
STAGE="$ROOT/.staging_${SLURM_JOB_ID}"
mkdir -p "$STAGE"
cd "$STAGE"

echo "host=$(hostname) start=$(date -Is)"
echo "Downloading nr into staging $STAGE ..."
update_blastdb.pl --source ncbi --decompress --num_threads "${SLURM_CPUS_PER_TASK}" nr

# Derive the version from nr's own build date (authoritative), e.g. "May 20, 2026" -> 2026-05-20.
build_date_raw=$(blastdbcmd -db "$STAGE/nr" -info | sed -n 's/^Date:[[:space:]]*\([A-Za-z]* [0-9]*, [0-9]*\).*/\1/p' | head -1)
ver=$(date -d "$build_date_raw" +%F 2>/dev/null || date +%F)
DEST="$ROOT/$ver"

if [ -d "$DEST" ]; then
  echo "Version $ver already present at $DEST; discarding fresh download."
  rm -rf "$STAGE"
else
  mv "$STAGE" "$DEST"
  {
    echo "downloaded_at: $(date -Is)"
    echo "nr_build_date: $build_date_raw ($ver)"
    echo "source: https://ftp.ncbi.nlm.nih.gov/blast/db/ (update_blastdb.pl, blast+ 2.16.0)"
    echo
    echo "== blastdbcmd -info =="
    blastdbcmd -db "$DEST/nr" -info
    echo
    echo "== md5 of .pal/.pdb index files =="
    md5sum "$DEST"/nr.pal "$DEST"/*.pdb 2>/dev/null || true
  } > "$DEST/nr.RELEASE.txt"
  chmod -R g+rX "$DEST" 2>/dev/null || true
fi

ln -sfn "$ver" "$ROOT/latest"
echo "nr version $ver ready at $DEST ; latest -> $(readlink "$ROOT/latest")"
echo "done end=$(date -Is)"
