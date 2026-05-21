# Bad-Pixel Precision Iteration

Overlay colors: red=current kept, green=added candidate, blue=removed candidate.

## Config
median_size: `31`
mad_size: `31`
partial_z: `6.0`
partial_abs: `2.2`
partial_mad_floor: `0.18`
mild_z: `4.5`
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
proposed_count: `22349`
refined_count: `34286`
partial_candidate_count: `21140`
strong_whole_mla_count: `47`
weak_whole_kill_mla_count: `109`
added_count: `13371`
removed_count: `8829`
current_only_vs_proposed_count: `20766`
proposed_only_vs_current_count: `13371`
strict_count: `31273`
connected_mild_count: `22855`
median_abs_z_partial: `15.245423316955566`
roi_count: `12`

## Review Sets

### added_candidates

| rank | y0 | x0 | count | fraction |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 6480 | 8208 | 2676 | 0.032263 |
| 2 | 6048 | 8208 | 1931 | 0.023281 |
| 3 | 6624 | 8496 | 1760 | 0.021219 |
| 4 | 6624 | 7920 | 657 | 0.007921 |
| 5 | 3456 | 6048 | 450 | 0.005425 |
| 6 | 3744 | 8496 | 380 | 0.004581 |
| 7 | 0 | 8928 | 251 | 0.003026 |
| 8 | 5040 | 720 | 213 | 0.002568 |
| 9 | 6192 | 7920 | 194 | 0.002339 |
| 10 | 5904 | 4176 | 177 | 0.002134 |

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
| 8 | 1152 | 4896 | 211 | 0.002544 |
| 9 | 6624 | 2448 | 208 | 0.002508 |
| 10 | 432 | 5184 | 198 | 0.002387 |

### proposed_only_vs_current

| rank | y0 | x0 | count | fraction |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 6480 | 8208 | 2676 | 0.032263 |
| 2 | 6048 | 8208 | 1931 | 0.023281 |
| 3 | 6624 | 8496 | 1760 | 0.021219 |
| 4 | 6624 | 7920 | 657 | 0.007921 |
| 5 | 3456 | 6048 | 450 | 0.005425 |
| 6 | 3744 | 8496 | 380 | 0.004581 |
| 7 | 0 | 8928 | 251 | 0.003026 |
| 8 | 5040 | 720 | 213 | 0.002568 |
| 9 | 6192 | 7920 | 194 | 0.002339 |
| 10 | 5904 | 4176 | 177 | 0.002134 |
