# AlphaPeptSeq

## Development - to get started

Here’re the instructions for getting this project to run for now:

0. Create a new env with python>=3.12
1. Clone the repo and change the directory:
`git clone https://github.com/MannLabs/alphapeptseq.git | cd alphapeptseq`
2. Install the dependencies:
`pip install -e .[dev]`
`pre-commit install` (add hooks to avoid committing dirty code)
3. Create a directory for the data that Georg provided and copy the files there:
`ln -s /fs/pool/pool-mann-borgwardt/alphapeptseq ./data`
4. To try out the script you can just run the following command
`python alphapeptseq/running.py`
