Evaluation used all 104 available trials from 21 subjects.
No parameters were trained, so there is no train/test split and no subject leakage.
A detection is a true positive if it falls within ±60 ms of a unique reference event.
Timing errors are computed only on true-positive events, as (detected − reference) in milliseconds (positive = late).

### Overall

| Method | Event | N ref | Precision | Recall | F1 | Mean error (ms) | Median error (ms) | MAE (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gurchiek et al. (2020) | IC | 13817 | 0.569 | 0.567 | 0.568 | -27.2 | -31.1 | 31.3 |
| Gurchiek et al. (2020) | FC | 13831 | 0.822 | 0.818 | 0.820 | -10.3 | -10.0 | 21.1 |
| TKEO (Lozano-García et al., 2024) | IC | 13817 | 0.579 | 0.483 | 0.527 | -13.9 | -20.0 | 21.6 |
| TKEO (Lozano-García et al., 2024) | FC | 13831 | 0.557 | 0.466 | 0.508 | 20.8 | 30.0 | 30.6 |

### By condition

| Method | Event | Condition | N ref | Precision | Recall | F1 | MAE (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Gurchiek et al. (2020) | FC | Treadmill 2 km/h | 1535 | 0.397 | 0.393 | 0.395 | 33.0 |
| Gurchiek et al. (2020) | FC | Treadmill 3 km/h | 1888 | 0.696 | 0.691 | 0.693 | 24.9 |
| Gurchiek et al. (2020) | FC | Treadmill 4 km/h | 2155 | 0.899 | 0.892 | 0.895 | 17.0 |
| Gurchiek et al. (2020) | FC | Treadmill 5 km/h | 2351 | 0.935 | 0.928 | 0.931 | 16.3 |
| Gurchiek et al. (2020) | FC | Outdoor overground | 5902 | 0.898 | 0.899 | 0.899 | 22.3 |
| Gurchiek et al. (2020) | IC | Treadmill 2 km/h | 1526 | 0.615 | 0.610 | 0.612 | 24.0 |
| Gurchiek et al. (2020) | IC | Treadmill 3 km/h | 1893 | 0.787 | 0.779 | 0.783 | 27.5 |
| Gurchiek et al. (2020) | IC | Treadmill 4 km/h | 2153 | 0.750 | 0.745 | 0.747 | 29.7 |
| Gurchiek et al. (2020) | IC | Treadmill 5 km/h | 2348 | 0.807 | 0.802 | 0.805 | 29.3 |
| Gurchiek et al. (2020) | IC | Outdoor overground | 5897 | 0.328 | 0.329 | 0.329 | 40.9 |
| TKEO (Lozano-García et al., 2024) | FC | Treadmill 2 km/h | 1535 | 0.340 | 0.137 | 0.196 | 22.5 |
| TKEO (Lozano-García et al., 2024) | FC | Treadmill 3 km/h | 1888 | 0.659 | 0.502 | 0.570 | 26.5 |
| TKEO (Lozano-García et al., 2024) | FC | Treadmill 4 km/h | 2155 | 0.660 | 0.571 | 0.612 | 30.9 |
| TKEO (Lozano-García et al., 2024) | FC | Treadmill 5 km/h | 2351 | 0.486 | 0.456 | 0.470 | 39.2 |
| TKEO (Lozano-García et al., 2024) | FC | Outdoor overground | 5902 | 0.549 | 0.506 | 0.527 | 29.2 |
| TKEO (Lozano-García et al., 2024) | IC | Treadmill 2 km/h | 1526 | 0.117 | 0.047 | 0.067 | 28.8 |
| TKEO (Lozano-García et al., 2024) | IC | Treadmill 3 km/h | 1893 | 0.303 | 0.229 | 0.261 | 23.5 |
| TKEO (Lozano-García et al., 2024) | IC | Treadmill 4 km/h | 2153 | 0.637 | 0.549 | 0.590 | 17.7 |
| TKEO (Lozano-García et al., 2024) | IC | Treadmill 5 km/h | 2348 | 0.683 | 0.639 | 0.660 | 14.6 |
| TKEO (Lozano-García et al., 2024) | IC | Outdoor overground | 5897 | 0.642 | 0.591 | 0.615 | 25.5 |
