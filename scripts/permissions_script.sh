done
# Set your raven username
USERS=""

# Give read, write, execute permissions to each user
for user in $USERS; do
    setfacl -m u:username:x /u/phih
    setfacl -m u:username:x /u/phih/data
    setfacl -R -m user:$user:rwx /u/phih/Documents/data/alphapeptseq/
done

