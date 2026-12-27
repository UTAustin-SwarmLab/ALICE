# Inference details

All matrices use `[cause, effect]`, exclude self-edges, and preserve input column
order. The 454k checkpoint has 5,851,544 parameters, hidden size 256, head rank
128, three row-level blocks and two pooled blocks. Tables longer than 2,048 rows
are deterministically subsampled using the model's original row-selection rule.

`null_target` supplies a deterministic Gaussian placeholder, whose encoded token
is replaced by the learned null token. Its row and column are removed from the
returned matrix. `target` moves the designated variable to the target position,
then restores the original variable order in the output.

`target_permutation` samples up to `n_permutations` distinct target columns without
replacement and averages probabilities. Its returned logits are separately
averaged and therefore need not equal the logit of the averaged probabilities.

Each subgraph pass independently permutes the columns and takes the first
`min(subgraph_size, number_of_columns)` columns. In target mode, the last selected
column is the target. Logits are scattered back to the full matrix and averaged
only across passes that observed each pair. The sigmoid is applied afterwards.
`result.coverage` contains the contributing pass count for each directed pair.
Pairs never sampled receive logit 0 and probability 0.5, matching the paper
recipe. More passes may be needed on very wide tables. There is no guarantee
that a finite set of subsets covers every pair.

For narrow tables, all columns are retained, but their order and the target role
still vary. Subgraph aggregation therefore remains active even below 30 columns.

The released decoder was fitted using null-target predictions and is reused
across these modes, as in the paper. Its threshold depends on the distribution
of scores in the current table. Thresholding is strict (`score > threshold`).
When both directions survive, retain the stronger score; an exact tie retains
the lower-index to higher-index direction. Cycles longer than two may remain.
`result.threshold` reports the threshold used for this table.
