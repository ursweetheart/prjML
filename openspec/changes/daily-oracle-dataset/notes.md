# Notes

## Raw file on Drive (task 1.2)

- The Google Drive connector refuses uploads over 10 MB. The raw CSV is 119,302,323 bytes, `gzip -9` gives 35.8 MB and `xz -9e` gives 16.0 MB, so none of them could be uploaded from the local machine.
- Chosen on 2026-11-30 (option 1 of three): the notebook puts the file there itself. When `My Drive/prjML/dailyoracle/raw/` has neither the CSV nor a `.csv.gz`, cell 3 downloads the pinned revision `455b35b2…` from Hugging Face, checks its sha256 (`c8c0b5ad…`) and copies the CSV into `raw/`. Later runs read that copy. This path was run locally against a scratch Drive folder and gave output identical to the local conversion.
- Rejected alternatives: the user drags the file into Drive by hand (works, but is a manual step); uploading four gzip parts under 10 MB (needs extra joining code in the notebook for no gain).
- Drive IDs: `prjML` `1JzNEJUSOv0Ppv6zcrd69eIgrX69xTN82`, `prjML/dailyoracle` `1FjurgFl8JOP2wiuYcrnqXN6Pn302McqL`, `prjML/dailyoracle/raw` `1APrjucUTV_j17Pf7XEa3gRSgizUV9Wee`, notebook `1fg7GvDOw0nfmPw4rgM_VY5qWdfbhIif1`.
- First Colab run, 2026-11-29 19:28 UTC: Drive now holds `raw/mc_questions_2020-01-01_2026-07-18.csv` (119,302,323 bytes), `dailyoracle.jsonl` (14,342,944 bytes) and `dailyoracle_dropped.jsonl` (122 bytes), the same sizes as the local run. The Drive copies were compared by size only, not by sha256.

## Spec adjustment during apply

- `retrieved_at` is the date of the pinned revision (2026-07-19), not the raw file's modification date. A file date differs between the local machine and Colab and would break the byte-identical output the spec requires. The delta spec was updated to match.
