conda create -n alphapeptseq python=3.8 -y
conda activate alphapeptseq
pip install -e '../.[stable,development-stable]'
alphapeptseq
conda deactivate
