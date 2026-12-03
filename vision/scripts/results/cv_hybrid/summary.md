# Hybrid classifier (5-fold observation-grouped CV)

| Condition | folds | Macro-F1 | Accuracy | Post-moult recall |
|---|---|---|---|---|
| bioclip_global | 5 | 0.651 ± 0.061 | 0.671 ± 0.067 | 0.578 |
| bioclip_global_obs | 5 | 0.665 ± 0.081 | 0.685 ± 0.091 | 0.580 |
| geometry__oracle | 5 | 0.735 ± 0.031 | 0.752 ± 0.037 | 0.668 |
| geometry__rfdetr | 5 | 0.644 ± 0.057 | 0.676 ± 0.055 | 0.503 |
| geometry__rtdetr | 5 | 0.645 ± 0.047 | 0.670 ± 0.056 | 0.540 |
| geometry__yolo11n | 5 | 0.573 ± 0.036 | 0.606 ± 0.043 | 0.437 |
| geometry_obs__oracle | 5 | 0.736 ± 0.037 | 0.757 ± 0.042 | 0.650 |
| geometry_obs__rfdetr | 5 | 0.666 ± 0.076 | 0.697 ± 0.074 | 0.523 |
| geometry_obs__rtdetr | 5 | 0.675 ± 0.089 | 0.695 ± 0.099 | 0.585 |
| geometry_obs__yolo11n | 5 | 0.566 ± 0.077 | 0.610 ± 0.077 | 0.395 |
| hybrid_full__oracle | 5 | 0.755 ± 0.068 | 0.770 ± 0.076 | 0.685 |
| hybrid_full__rfdetr | 5 | 0.707 ± 0.069 | 0.727 ± 0.076 | 0.607 |
| hybrid_full__rtdetr | 5 | 0.675 ± 0.071 | 0.693 ± 0.079 | 0.594 |
| hybrid_full__yolo11n | 5 | 0.639 ± 0.070 | 0.662 ± 0.083 | 0.543 |
| hybrid_full_obs__oracle | 5 | 0.790 ± 0.074 | 0.803 ± 0.079 | 0.721 |
| hybrid_full_obs__rfdetr | 5 | 0.734 ± 0.073 | 0.754 ± 0.080 | 0.623 |
| hybrid_full_obs__rtdetr | 5 | 0.678 ± 0.093 | 0.693 ± 0.096 | 0.637 |
| hybrid_full_obs__yolo11n | 5 | 0.648 ± 0.086 | 0.674 ± 0.095 | 0.545 |
| hybrid_global__oracle | 5 | 0.744 ± 0.081 | 0.758 ± 0.087 | 0.685 |
| hybrid_global__rfdetr | 5 | 0.670 ± 0.053 | 0.692 ± 0.065 | 0.573 |
| hybrid_global__rtdetr | 5 | 0.654 ± 0.060 | 0.672 ± 0.071 | 0.591 |
| hybrid_global__yolo11n | 5 | 0.617 ± 0.066 | 0.641 ± 0.073 | 0.521 |
| hybrid_global_obs__oracle | 5 | 0.759 ± 0.082 | 0.772 ± 0.088 | 0.712 |
| hybrid_global_obs__rfdetr | 5 | 0.671 ± 0.090 | 0.698 ± 0.100 | 0.554 |
| hybrid_global_obs__rtdetr | 5 | 0.651 ± 0.085 | 0.672 ± 0.095 | 0.569 |
| hybrid_global_obs__yolo11n | 5 | 0.631 ± 0.088 | 0.655 ± 0.096 | 0.534 |
