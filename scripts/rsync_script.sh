# Set your raven username
RAVEN_USER=phih
RAVEN_ROOT=/u/phih/Documents/data/alphapeptseq/

rsync -avzrP --files-from=scripts/list_of_folders_to_sync.txt /fs/pool/pool-mann-borgwardt/alphapeptseq/ $RAVEN_USER@raven.mpcdf.mpg.de:$RAVEN_ROOT
