conda create -n alphapeptseq_pip_test python=3.8 -y
conda activate alphapeptseq_pip_test
pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple "alphapeptseq[stable]"
alphapeptseq
conda deactivate
