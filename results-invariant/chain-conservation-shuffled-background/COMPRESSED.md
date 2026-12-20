# Compressed account-role files

In every run directory here, `accounts_theta_0.2.tsv` (the accounts at
intermediate positions of the mined chains) was written by the run uncompressed and then stored as
`accounts_theta_0.2.tsv.gz` (`gzip -n -9`, no timestamp, so recompressing gives the same bytes), because
the uncompressed files reach 49 MB. `large_files.sha256` and `large_files.size` give the sha256 and
size of the **uncompressed** files as the run wrote them; every `.gz` was checked to decompress to
exactly those bytes before the uncompressed file was removed:

    gunzip -c accounts_theta_0.2.tsv.gz | shasum -a 256

Readers in `experiments/scripts/` accept either form.
