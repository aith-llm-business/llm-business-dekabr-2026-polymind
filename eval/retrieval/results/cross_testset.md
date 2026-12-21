# Paired comparison of testsets against testset_clean (shared ids)

| testset | mode | n | pass@5: only reference / only other | sign test p | MRR diff | randomization p |
|---|---|---|---|---|---|---|
| testset_dirty_rewritten | hybrid | 37 | 3 / 1 | 0.625 | +0.027 | 0.8141 |
| testset_dirty_rewritten | hybrid_no_cut | 37 | 2 / 0 | 0.5 | +0.032 | 0.5041 |
| testset_dirty_rewritten | dense | 37 | 2 / 0 | 0.5 | +0.036 | 0.3769 |
| testset_dirty_rewritten | bm25 | 37 | 7 / 0 | 0.0156 | +0.158 | 0.0033 |
