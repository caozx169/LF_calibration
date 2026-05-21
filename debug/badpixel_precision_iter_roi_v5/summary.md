# Bad-Pixel Precision Iteration

Overlay colors: red=current kept, green=added candidate, blue=removed candidate.

## Config
median_size: `31`
mad_size: `31`
partial_z: `8.0`
partial_abs: `3.4`
partial_mad_floor: `0.18`
mild_z: `5.5`
mild_abs: `1.7`
connected_min_pixels: `3`
line_neighbor_min: `3`
whole_z: `7.0`
whole_ratio_low: `0.72`
whole_ratio_high: `1.55`
whole_min_bad_offsets: `9`
enable_partial_count_whole: `False`
false_positive_min_support: `2`
review_window: `288`
review_stride: `144`
review_top_k: `10`
review_min_distance: `288`

## Counts
current_count: `29744`
proposed_count: `16961`
refined_count: `29303`
conservative_refined_count: `33431`
partial_candidate_count: `15656`
line_added_count: `3687`
blob_added_count: `4447`
strong_whole_mla_count: `45`
weak_whole_kill_mla_count: `109`
added_count: `8388`
removed_count: `8829`
current_only_vs_proposed_count: `21171`
proposed_only_vs_current_count: `8388`
strict_count: `16226`
connected_mild_count: `21460`
median_abs_z_partial: `18.67512321472168`
roi_count: `12`

## Interpretation
conservative_refined_mask keeps the current mask and adds only line-structured partial candidates.
refined_mask additionally includes strong whole-MLA candidates and removes weak current whole-MLA kills; review before using it.
line_added_candidates are the primary missing-defect candidates.
blob_added_candidates are ambiguous candidates and should not be accepted without image review.
removed_candidates are possible false-positive current whole-MLA kills.

## Review Sets

### added_candidates

| rank | y0 | x0 | count | fraction |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 6624 | 8352 | 1547 | 0.018651 |
| 2 | 6336 | 8208 | 1270 | 0.015312 |
| 3 | 6048 | 8208 | 1249 | 0.015058 |
| 4 | 6624 | 8064 | 519 | 0.006257 |
| 5 | 6624 | 8640 | 421 | 0.005076 |
| 6 | 3456 | 6048 | 373 | 0.004497 |
| 7 | 5040 | 720 | 206 | 0.002484 |
| 8 | 0 | 8928 | 182 | 0.002194 |
| 9 | 6624 | 7776 | 174 | 0.002098 |
| 10 | 3744 | 8496 | 163 | 0.001965 |

### line_added_candidates

| rank | y0 | x0 | count | fraction |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 6048 | 8208 | 692 | 0.008343 |
| 2 | 6624 | 8352 | 692 | 0.008343 |
| 3 | 6336 | 8208 | 529 | 0.006378 |
| 4 | 3456 | 6048 | 242 | 0.002918 |
| 5 | 6624 | 8640 | 185 | 0.002230 |
| 6 | 6624 | 8064 | 158 | 0.001905 |
| 7 | 5040 | 576 | 95 | 0.001145 |
| 8 | 0 | 144 | 89 | 0.001073 |
| 9 | 0 | 8784 | 76 | 0.000916 |
| 10 | 5904 | 4176 | 73 | 0.000880 |

### blob_added_candidates

| rank | y0 | x0 | count | fraction |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 6480 | 8208 | 871 | 0.010501 |
| 2 | 6624 | 8496 | 672 | 0.008102 |
| 3 | 6048 | 8208 | 557 | 0.006715 |
| 4 | 6624 | 7920 | 252 | 0.003038 |
| 5 | 3456 | 6048 | 131 | 0.001579 |
| 6 | 3744 | 8496 | 110 | 0.001326 |
| 7 | 6192 | 7920 | 73 | 0.000880 |
| 8 | 5040 | 720 | 64 | 0.000772 |
| 9 | 5904 | 4176 | 64 | 0.000772 |
| 10 | 0 | 8928 | 62 | 0.000747 |

### removed_candidates

| rank | y0 | x0 | count | fraction |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 432 | 7776 | 243 | 0.002930 |
| 2 | 5328 | 2304 | 243 | 0.002930 |
| 3 | 5904 | 6768 | 243 | 0.002930 |
| 4 | 432 | 8064 | 162 | 0.001953 |
| 5 | 720 | 3744 | 162 | 0.001953 |
| 6 | 1152 | 4896 | 162 | 0.001953 |
| 7 | 1440 | 6192 | 162 | 0.001953 |
| 8 | 1584 | 2304 | 162 | 0.001953 |
| 9 | 2016 | 3456 | 162 | 0.001953 |
| 10 | 2160 | 4752 | 162 | 0.001953 |

### current_only_vs_local_median

| rank | y0 | x0 | count | fraction |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3168 | 4608 | 287 | 0.003460 |
| 2 | 432 | 7920 | 259 | 0.003123 |
| 3 | 5904 | 6768 | 249 | 0.003002 |
| 4 | 5328 | 2304 | 248 | 0.002990 |
| 5 | 1584 | 2304 | 240 | 0.002894 |
| 6 | 2304 | 5472 | 239 | 0.002881 |
| 7 | 2160 | 4752 | 220 | 0.002652 |
| 8 | 144 | 1296 | 212 | 0.002556 |
| 9 | 1152 | 4896 | 211 | 0.002544 |
| 10 | 6624 | 2448 | 208 | 0.002508 |

### proposed_only_vs_current

| rank | y0 | x0 | count | fraction |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 6624 | 8352 | 1547 | 0.018651 |
| 2 | 6336 | 8208 | 1270 | 0.015312 |
| 3 | 6048 | 8208 | 1249 | 0.015058 |
| 4 | 6624 | 8064 | 519 | 0.006257 |
| 5 | 6624 | 8640 | 421 | 0.005076 |
| 6 | 3456 | 6048 | 373 | 0.004497 |
| 7 | 5040 | 720 | 206 | 0.002484 |
| 8 | 0 | 8928 | 182 | 0.002194 |
| 9 | 6624 | 7776 | 174 | 0.002098 |
| 10 | 3744 | 8496 | 163 | 0.001965 |
