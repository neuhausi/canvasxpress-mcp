# Supplement fixtures (synthetic)

These CSVs are **synthetic data authored for the tests** — they are NOT extracted from any third-party
article, so they carry no external licence. They exercise `resolve_data.select_table` /
`map_columns` / `build_from_table` deterministically with known ground truth:

- `de_fig2_comparisonA.csv` — the DE table for "Figure 2" (25 genes; 23 with a numeric padj;
  8 significant at |log2FC|>1 & padj<0.05). The correct selection for a Figure-2 volcano.
- `de_comparisonB_tumor_vs_normal.csv` — a DE table for a *different* comparison (a distractor:
  has the required columns but is not Figure 2's).
- `sample_metadata.csv` — a sample sheet (distractor: no DE columns → fails the required-column test).
- `km_survival.csv` — a per-subject survival table (time/event/arm) for the KaplanMeier build path.

Real CC-BY paper supplements can be snapshotted here the same way when a specific figure is reconstructed.
