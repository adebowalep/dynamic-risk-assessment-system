# Data pipeline

## Contract

| Column | Rule |
|---|---|
| `corporation` | Required, no missing values |
| `lastmonth_activity`, `lastyear_activity`, `number_of_employees` | Numeric, not negative or infinite, at most 20% missing per file |
| `exited` | Optional. If present, only 0 or 1 |

A file with `exited` is a labeled batch; without it, an unlabeled batch used only
for drift monitoring. Any violation rejects the whole file and records why.
Unexpected columns are ignored with a warning.

## Change detection and identity

Every file is hashed. The manifest distinguishes new, modified and removed files,
and the dataset version is a hash over accepted file hashes. Unchanged inputs do
nothing. The manifest is committed only after a run succeeds, so failures retry.

Exact duplicate rows are removed. If the same corporation and features appear with
different labels, the later file wins and the conflict is counted.

## Delayed labels

Score first, learn later: unlabeled batches and logged API traffic are monitored
for drift. When outcomes become known, add a labeled CSV to the input folder; that
run measures performance and may retrain. There is no automatic join back to
earlier predictions; supply the features with the labels.

Ordering of "recent" batches follows file names, so use sortable names.
