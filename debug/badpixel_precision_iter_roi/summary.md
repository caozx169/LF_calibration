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
whole_z: `7.0`
whole_ratio_low: `0.72`
whole_ratio_high: `1.55`
whole_min_bad_offsets: `9`
false_positive_min_support: `2`
review_window: `288`
review_stride: `144`
review_top_k: `10`
review_min_distance: `288`

## Counts
current_count: `29744`
proposed_count: `81974`
refined_count: `93112`
partial_candidate_count: `25226`
strong_whole_mla_count: `952`
weak_whole_kill_mla_count: `109`
added_count: `72197`
removed_count: `8829`
current_only_vs_proposed_count: `19967`
proposed_only_vs_current_count: `72197`
strict_count: `31273`
connected_mild_count: `38875`
median_abs_z_partial: `13.402585983276367`
roi_count: `12`

## Review Sets

### added_candidates

| rank | y0 | x0 | count | fraction |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 6480 | 8208 | 16009 | 0.193010 |
| 2 | 6192 | 8208 | 9164 | 0.110484 |
| 3 | 6624 | 8496 | 8794 | 0.106023 |
| 4 | 6624 | 7920 | 3706 | 0.044681 |
| 5 | 5904 | 8208 | 2817 | 0.033963 |
| 6 | 6192 | 7920 | 1814 | 0.021870 |
| 7 | 0 | 8928 | 1379 | 0.016626 |
| 8 | 3456 | 6048 | 1321 | 0.015926 |
| 9 | 5040 | 720 | 878 | 0.010585 |
| 10 | 3744 | 8496 | 848 | 0.010224 |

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
| 1 | 6480 | 8208 | 16009 | 0.193010 |
| 2 | 6192 | 8208 | 9164 | 0.110484 |
| 3 | 6624 | 8496 | 8794 | 0.106023 |
| 4 | 6624 | 7920 | 3706 | 0.044681 |
| 5 | 5904 | 8208 | 2817 | 0.033963 |
| 6 | 6192 | 7920 | 1814 | 0.021870 |
| 7 | 0 | 8928 | 1379 | 0.016626 |
| 8 | 3456 | 6048 | 1321 | 0.015926 |
| 9 | 5040 | 720 | 878 | 0.010585 |
| 10 | 3744 | 8496 | 848 | 0.010224 |
