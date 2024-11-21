# Set your raven username
USERS=""
FOLDER="/u/phih/Documents/data/alphapeptseq/"

# Give read, write, execute permissions to each user
for user in $USERS; do
    setfacl -R -m user:$user:rwx $FOLDER
done
