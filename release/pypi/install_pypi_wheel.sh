conda create -n alphapeptseq_pip_test python=3.8 -y
conda activate alphapeptseq_pip_test
pip install "alphapeptseq[stable]"
alphapeptseq
conda deactivate
