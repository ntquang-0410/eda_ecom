# NLLB-600M — 10-run campaign (max_seq=1792)

Train split only (đã loại sản phẩm eval), budget 4M token (~0.936 epoch).

| Cell | Seeds | COMET-da 1688 (mean ± sd) | COMET-QE Tiki (mean ± sd) |
|---|---:|---:|---:|
| nllb_a_1792 | 123, 2024, 2025, 42, 7 | 0.6123 ± 0.0010 | -1.0044 ± 0.0041 |
| nllb_b_sub427_1792 | 123, 2024, 2025, 42, 7 | 0.5993 ± 0.0026 | -1.0035 ± 0.0032 |

Per-seed:

| cell               | description                      |   seed |   n |   coverage |   comet_da_1688 |   comet_qe_tiki |   bleu_1688 |   chrf_1688 |
|:-------------------|:---------------------------------|-------:|----:|-----------:|----------------:|----------------:|------------:|------------:|
| nllb_a_1792        | A_train natural (4.27M)          |    123 | 858 |          1 |        0.611545 |       -0.997607 |     19.0392 |     25.2984 |
| nllb_a_1792        | A_train natural (4.27M)          |   2024 | 858 |          1 |        0.611512 |       -1.00341  |     19.3393 |     25.4843 |
| nllb_a_1792        | A_train natural (4.27M)          |   2025 | 858 |          1 |        0.611741 |       -1.00647  |     19.2247 |     25.5422 |
| nllb_a_1792        | A_train natural (4.27M)          |     42 | 858 |          1 |        0.612626 |       -1.00808  |     19.12   |     25.4675 |
| nllb_a_1792        | A_train natural (4.27M)          |      7 | 858 |          1 |        0.613876 |       -1.0063   |     19.1315 |     25.4708 |
| nllb_b_sub427_1792 | B_train subsample 4.27M balanced |    123 | 858 |          1 |        0.602157 |       -1.00767  |     17.1167 |     23.8721 |
| nllb_b_sub427_1792 | B_train subsample 4.27M balanced |   2024 | 858 |          1 |        0.600537 |       -1.003    |     17.174  |     23.9889 |
| nllb_b_sub427_1792 | B_train subsample 4.27M balanced |   2025 | 858 |          1 |        0.59898  |       -1.00521  |     17.2895 |     24.0785 |
| nllb_b_sub427_1792 | B_train subsample 4.27M balanced |     42 | 858 |          1 |        0.599495 |       -1.00276  |     17.1668 |     23.9071 |
| nllb_b_sub427_1792 | B_train subsample 4.27M balanced |      7 | 858 |          1 |        0.595173 |       -0.998968 |     17.1647 |     23.7041 |
