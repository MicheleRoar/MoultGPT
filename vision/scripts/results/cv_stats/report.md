# Cross-validation statistics

624 held-out images, 5 folds, 5000 cluster-bootstrap resamples (observations within folds).

| Condition | Accuracy [95% CI] | Macro-F1 [95% CI] | Post-moult recall [95% CI] | Macro-F1 fold mean ± SD |
|---|---|---|---|---|
| hybrid_full_obs__oracle[hybrid] | 0.801 [0.750, 0.848] | 0.788 [0.734, 0.837] | 0.721 [0.632, 0.806] | 0.790 ± 0.074 |
| hybrid_global_obs__oracle[hybrid] | 0.771 [0.718, 0.824] | 0.759 [0.702, 0.814] | 0.708 [0.616, 0.797] | 0.759 ± 0.082 |
| hybrid_full__oracle[hybrid] | 0.768 [0.723, 0.809] | 0.753 [0.706, 0.797] | 0.683 [0.604, 0.762] | 0.755 ± 0.068 |
| hybrid_global__oracle[hybrid] | 0.756 [0.711, 0.801] | 0.743 [0.695, 0.789] | 0.683 [0.602, 0.762] | 0.744 ± 0.081 |
| geometry_obs__oracle[hybrid] | 0.756 [0.702, 0.809] | 0.739 [0.680, 0.795] | 0.650 [0.553, 0.744] | 0.736 ± 0.037 |
| geometry__oracle[hybrid] | 0.752 [0.705, 0.798] | 0.737 [0.686, 0.785] | 0.667 [0.581, 0.751] | 0.735 ± 0.031 |
| oracle | 0.752 [0.705, 0.798] | 0.737 [0.686, 0.785] | 0.667 [0.581, 0.751] | 0.735 ± 0.031 |
| hybrid_full_obs__rfdetr[hybrid] | 0.753 [0.700, 0.803] | 0.733 [0.674, 0.786] | 0.621 [0.523, 0.713] | 0.734 ± 0.073 |
| hybrid_full__rfdetr[hybrid] | 0.726 [0.681, 0.769] | 0.706 [0.656, 0.751] | 0.604 [0.522, 0.683] | 0.707 ± 0.069 |
| hybrid_full_obs__rtdetr[hybrid] | 0.692 [0.635, 0.750] | 0.679 [0.618, 0.738] | 0.633 [0.537, 0.726] | 0.678 ± 0.093 |
| hybrid_full__rtdetr[hybrid] | 0.692 [0.647, 0.736] | 0.673 [0.626, 0.719] | 0.588 [0.511, 0.661] | 0.675 ± 0.071 |
| geometry_obs__rtdetr[hybrid] | 0.694 [0.637, 0.750] | 0.673 [0.611, 0.731] | 0.575 [0.474, 0.673] | 0.675 ± 0.089 |
| hybrid_global_obs__rfdetr[hybrid] | 0.696 [0.636, 0.752] | 0.671 [0.607, 0.731] | 0.550 [0.448, 0.651] | 0.671 ± 0.090 |
| hybrid_global__rfdetr[hybrid] | 0.691 [0.644, 0.736] | 0.670 [0.620, 0.717] | 0.571 [0.490, 0.651] | 0.670 ± 0.053 |
| geometry_obs__rfdetr[hybrid] | 0.696 [0.636, 0.752] | 0.666 [0.600, 0.727] | 0.517 [0.414, 0.616] | 0.666 ± 0.076 |
| bioclip_global_obs[hybrid] | 0.683 [0.625, 0.737] | 0.663 [0.601, 0.719] | 0.575 [0.473, 0.675] | 0.665 ± 0.081 |
| hybrid_global__rtdetr[hybrid] | 0.671 [0.626, 0.716] | 0.655 [0.605, 0.700] | 0.588 [0.511, 0.660] | 0.654 ± 0.060 |
| hybrid_global_obs__rtdetr[hybrid] | 0.671 [0.613, 0.728] | 0.653 [0.590, 0.711] | 0.571 [0.470, 0.669] | 0.651 ± 0.085 |
| bioclip_global[hybrid] | 0.670 [0.620, 0.717] | 0.652 [0.602, 0.699] | 0.575 [0.491, 0.658] | 0.651 ± 0.061 |
| image_bioclip | 0.670 [0.620, 0.717] | 0.652 [0.602, 0.699] | 0.575 [0.491, 0.658] | 0.651 ± 0.061 |
| hybrid_full_obs__yolo11n[hybrid] | 0.673 [0.613, 0.728] | 0.651 [0.588, 0.710] | 0.546 [0.444, 0.645] | 0.648 ± 0.086 |
| geometry__rtdetr[hybrid] | 0.670 [0.628, 0.713] | 0.646 [0.601, 0.691] | 0.533 [0.460, 0.605] | 0.645 ± 0.047 |
| rtdetr[detbench] | 0.670 [0.628, 0.713] | 0.646 [0.601, 0.691] | 0.533 [0.460, 0.605] | 0.645 ± 0.047 |
| rfdetr[detbench] | 0.675 [0.629, 0.719] | 0.644 [0.595, 0.690] | 0.496 [0.419, 0.572] | 0.644 ± 0.057 |
| geometry__rfdetr[hybrid] | 0.675 [0.629, 0.719] | 0.644 [0.595, 0.690] | 0.496 [0.419, 0.572] | 0.644 ± 0.057 |
| hybrid_full__yolo11n[hybrid] | 0.660 [0.612, 0.707] | 0.639 [0.589, 0.687] | 0.542 [0.460, 0.622] | 0.639 ± 0.070 |
| image_cnn | 0.675 [0.622, 0.723] | 0.637 [0.581, 0.688] | 0.458 [0.372, 0.546] | 0.625 ± 0.055 |
| hybrid_global_obs__yolo11n[hybrid] | 0.654 [0.595, 0.710] | 0.633 [0.570, 0.691] | 0.533 [0.431, 0.633] | 0.631 ± 0.088 |
| pipeline | 0.652 [0.606, 0.697] | 0.627 [0.578, 0.673] | 0.508 [0.431, 0.583] | 0.629 ± 0.079 |
| hybrid_global__yolo11n[hybrid] | 0.639 [0.588, 0.686] | 0.618 [0.564, 0.669] | 0.521 [0.433, 0.606] | 0.617 ± 0.066 |
| yolo11s[detbench] | 0.628 [0.582, 0.671] | 0.598 [0.552, 0.640] | 0.450 [0.383, 0.517] | 0.598 ± 0.033 |
| singleclass[detbench] | 0.612 [0.565, 0.659] | 0.594 [0.546, 0.641] | 0.512 [0.440, 0.585] | 0.593 ± 0.040 |
| yolo11m[detbench] | 0.604 [0.557, 0.651] | 0.580 [0.531, 0.627] | 0.463 [0.385, 0.538] | 0.581 ± 0.060 |
| geometry__yolo11n[hybrid] | 0.606 [0.559, 0.651] | 0.575 [0.526, 0.621] | 0.433 [0.358, 0.506] | 0.573 ± 0.036 |
| yolo11n[detbench] | 0.606 [0.559, 0.651] | 0.575 [0.526, 0.621] | 0.433 [0.358, 0.506] | 0.573 ± 0.036 |
| tiled[detbench] | 0.606 [0.559, 0.655] | 0.574 [0.525, 0.625] | 0.425 [0.350, 0.506] | 0.574 ± 0.049 |
| image_cnn_iv | 0.604 [0.554, 0.655] | 0.570 [0.517, 0.621] | 0.417 [0.336, 0.502] | 0.569 ± 0.044 |
| geometry_obs__yolo11n[hybrid] | 0.609 [0.548, 0.669] | 0.567 [0.501, 0.629] | 0.383 [0.282, 0.482] | 0.566 ± 0.077 |
| majority_baseline | 0.615 [0.553, 0.677] | 0.381 [0.356, 0.404] | 0.000 [0.000, 0.000] | 0.381 ± 0.018 |

## Paired differences (A − B)

| A | B | Metric | Difference [95% CI] | p |
|---|---|---|---|---|
| bioclip_global[hybrid] | pipeline | accuracy | +0.018 [-0.045, +0.079] | 0.5896 |
| bioclip_global[hybrid] | pipeline | macro_f1 | +0.024 [-0.041, +0.090] | 0.4532 |
| bioclip_global[hybrid] | pipeline | recall_post_moult | +0.067 [-0.036, +0.165] | 0.2000 |
| bioclip_global_obs[hybrid] | pipeline | accuracy | +0.030 [-0.041, +0.098] | 0.3996 |
| bioclip_global_obs[hybrid] | pipeline | macro_f1 | +0.036 [-0.041, +0.108] | 0.3476 |
| bioclip_global_obs[hybrid] | pipeline | recall_post_moult | +0.067 [-0.055, +0.183] | 0.2956 |
| geometry__oracle[hybrid] | pipeline | accuracy | +0.099 [+0.048, +0.152] | 0.0002 |
| geometry__oracle[hybrid] | pipeline | macro_f1 | +0.109 [+0.057, +0.163] | 0.0002 |
| geometry__oracle[hybrid] | pipeline | recall_post_moult | +0.158 [+0.078, +0.242] | 0.0004 |
| geometry__rfdetr[hybrid] | pipeline | accuracy | +0.022 [-0.021, +0.064] | 0.3352 |
| geometry__rfdetr[hybrid] | pipeline | macro_f1 | +0.017 [-0.030, +0.060] | 0.4732 |
| geometry__rfdetr[hybrid] | pipeline | recall_post_moult | -0.012 [-0.085, +0.059] | 0.7896 |
| geometry__rtdetr[hybrid] | pipeline | accuracy | +0.018 [-0.026, +0.060] | 0.4268 |
| geometry__rtdetr[hybrid] | pipeline | macro_f1 | +0.019 [-0.026, +0.062] | 0.3960 |
| geometry__rtdetr[hybrid] | pipeline | recall_post_moult | +0.025 [-0.040, +0.088] | 0.4776 |
| geometry__yolo11n[hybrid] | pipeline | accuracy | -0.046 [-0.086, -0.008] | 0.0204 |
| geometry__yolo11n[hybrid] | pipeline | macro_f1 | -0.053 [-0.094, -0.012] | 0.0132 |
| geometry__yolo11n[hybrid] | pipeline | recall_post_moult | -0.075 [-0.141, -0.009] | 0.0316 |
| geometry_obs__oracle[hybrid] | pipeline | accuracy | +0.104 [+0.048, +0.161] | 0.0008 |
| geometry_obs__oracle[hybrid] | pipeline | macro_f1 | +0.112 [+0.054, +0.170] | 0.0002 |
| geometry_obs__oracle[hybrid] | pipeline | recall_post_moult | +0.142 [+0.055, +0.229] | 0.0012 |
| geometry_obs__rfdetr[hybrid] | pipeline | accuracy | +0.043 [-0.011, +0.095] | 0.1212 |
| geometry_obs__rfdetr[hybrid] | pipeline | macro_f1 | +0.038 [-0.021, +0.095] | 0.2004 |
| geometry_obs__rfdetr[hybrid] | pipeline | recall_post_moult | +0.008 [-0.086, +0.100] | 0.8664 |
| geometry_obs__rtdetr[hybrid] | pipeline | accuracy | +0.042 [-0.011, +0.094] | 0.1284 |
| geometry_obs__rtdetr[hybrid] | pipeline | macro_f1 | +0.046 [-0.009, +0.100] | 0.0960 |
| geometry_obs__rtdetr[hybrid] | pipeline | recall_post_moult | +0.067 [-0.014, +0.150] | 0.1188 |
| geometry_obs__yolo11n[hybrid] | pipeline | accuracy | -0.043 [-0.097, +0.008] | 0.1132 |
| geometry_obs__yolo11n[hybrid] | pipeline | macro_f1 | -0.061 [-0.120, -0.003] | 0.0432 |
| geometry_obs__yolo11n[hybrid] | pipeline | recall_post_moult | -0.125 [-0.219, -0.029] | 0.0092 |
| hybrid_full__oracle[hybrid] | pipeline | accuracy | +0.115 [+0.064, +0.169] | 0.0002 |
| hybrid_full__oracle[hybrid] | pipeline | macro_f1 | +0.126 [+0.072, +0.181] | 0.0002 |
| hybrid_full__oracle[hybrid] | pipeline | recall_post_moult | +0.175 [+0.091, +0.258] | 0.0002 |
| hybrid_full__rfdetr[hybrid] | pipeline | accuracy | +0.074 [+0.022, +0.125] | 0.0052 |
| hybrid_full__rfdetr[hybrid] | pipeline | macro_f1 | +0.079 [+0.024, +0.133] | 0.0048 |
| hybrid_full__rfdetr[hybrid] | pipeline | recall_post_moult | +0.096 [+0.010, +0.181] | 0.0296 |
| hybrid_full__rtdetr[hybrid] | pipeline | accuracy | +0.040 [-0.011, +0.093] | 0.1364 |
| hybrid_full__rtdetr[hybrid] | pipeline | macro_f1 | +0.046 [-0.005, +0.099] | 0.0832 |
| hybrid_full__rtdetr[hybrid] | pipeline | recall_post_moult | +0.079 [+0.005, +0.153] | 0.0408 |
| hybrid_full__yolo11n[hybrid] | pipeline | accuracy | +0.008 [-0.046, +0.063] | 0.7920 |
| hybrid_full__yolo11n[hybrid] | pipeline | macro_f1 | +0.012 [-0.043, +0.069] | 0.6764 |
| hybrid_full__yolo11n[hybrid] | pipeline | recall_post_moult | +0.033 [-0.051, +0.119] | 0.4552 |
| hybrid_full_obs__oracle[hybrid] | pipeline | accuracy | +0.149 [+0.092, +0.205] | 0.0002 |
| hybrid_full_obs__oracle[hybrid] | pipeline | macro_f1 | +0.161 [+0.102, +0.218] | 0.0002 |
| hybrid_full_obs__oracle[hybrid] | pipeline | recall_post_moult | +0.213 [+0.123, +0.302] | 0.0002 |
| hybrid_full_obs__rfdetr[hybrid] | pipeline | accuracy | +0.101 [+0.045, +0.157] | 0.0016 |
| hybrid_full_obs__rfdetr[hybrid] | pipeline | macro_f1 | +0.106 [+0.046, +0.165] | 0.0016 |
| hybrid_full_obs__rfdetr[hybrid] | pipeline | recall_post_moult | +0.113 [+0.022, +0.202] | 0.0160 |
| hybrid_full_obs__rtdetr[hybrid] | pipeline | accuracy | +0.040 [-0.022, +0.100] | 0.2048 |
| hybrid_full_obs__rtdetr[hybrid] | pipeline | macro_f1 | +0.051 [-0.010, +0.112] | 0.1004 |
| hybrid_full_obs__rtdetr[hybrid] | pipeline | recall_post_moult | +0.125 [+0.039, +0.211] | 0.0068 |
| hybrid_full_obs__yolo11n[hybrid] | pipeline | accuracy | +0.021 [-0.042, +0.083] | 0.5412 |
| hybrid_full_obs__yolo11n[hybrid] | pipeline | macro_f1 | +0.024 [-0.043, +0.089] | 0.4868 |
| hybrid_full_obs__yolo11n[hybrid] | pipeline | recall_post_moult | +0.037 [-0.068, +0.138] | 0.4996 |
| hybrid_global__oracle[hybrid] | pipeline | accuracy | +0.104 [+0.051, +0.157] | 0.0002 |
| hybrid_global__oracle[hybrid] | pipeline | macro_f1 | +0.115 [+0.061, +0.170] | 0.0002 |
| hybrid_global__oracle[hybrid] | pipeline | recall_post_moult | +0.175 [+0.094, +0.261] | 0.0002 |
| hybrid_global__rfdetr[hybrid] | pipeline | accuracy | +0.038 [-0.013, +0.090] | 0.1528 |
| hybrid_global__rfdetr[hybrid] | pipeline | macro_f1 | +0.042 [-0.010, +0.095] | 0.1192 |
| hybrid_global__rfdetr[hybrid] | pipeline | recall_post_moult | +0.062 [-0.013, +0.139] | 0.1244 |
| hybrid_global__rtdetr[hybrid] | pipeline | accuracy | +0.019 [-0.035, +0.073] | 0.4960 |
| hybrid_global__rtdetr[hybrid] | pipeline | macro_f1 | +0.027 [-0.026, +0.080] | 0.3056 |
| hybrid_global__rtdetr[hybrid] | pipeline | recall_post_moult | +0.079 [+0.008, +0.149] | 0.0352 |
| hybrid_global__yolo11n[hybrid] | pipeline | accuracy | -0.013 [-0.068, +0.043] | 0.6652 |
| hybrid_global__yolo11n[hybrid] | pipeline | macro_f1 | -0.009 [-0.067, +0.048] | 0.7508 |
| hybrid_global__yolo11n[hybrid] | pipeline | recall_post_moult | +0.013 [-0.077, +0.104] | 0.8084 |
| hybrid_global_obs__oracle[hybrid] | pipeline | accuracy | +0.119 [+0.059, +0.179] | 0.0002 |
| hybrid_global_obs__oracle[hybrid] | pipeline | macro_f1 | +0.131 [+0.071, +0.193] | 0.0002 |
| hybrid_global_obs__oracle[hybrid] | pipeline | recall_post_moult | +0.200 [+0.110, +0.291] | 0.0002 |
| hybrid_global_obs__rfdetr[hybrid] | pipeline | accuracy | +0.043 [-0.018, +0.103] | 0.1664 |
| hybrid_global_obs__rfdetr[hybrid] | pipeline | macro_f1 | +0.044 [-0.021, +0.106] | 0.1708 |
| hybrid_global_obs__rfdetr[hybrid] | pipeline | recall_post_moult | +0.042 [-0.051, +0.134] | 0.3888 |
| hybrid_global_obs__rtdetr[hybrid] | pipeline | accuracy | +0.019 [-0.045, +0.083] | 0.5780 |
| hybrid_global_obs__rtdetr[hybrid] | pipeline | macro_f1 | +0.025 [-0.040, +0.089] | 0.4560 |
| hybrid_global_obs__rtdetr[hybrid] | pipeline | recall_post_moult | +0.062 [-0.029, +0.154] | 0.1936 |
| hybrid_global_obs__yolo11n[hybrid] | pipeline | accuracy | +0.002 [-0.060, +0.065] | 0.9800 |
| hybrid_global_obs__yolo11n[hybrid] | pipeline | macro_f1 | +0.005 [-0.060, +0.069] | 0.8708 |
| hybrid_global_obs__yolo11n[hybrid] | pipeline | recall_post_moult | +0.025 [-0.075, +0.121] | 0.6244 |
| image_bioclip | pipeline | accuracy | +0.018 [-0.045, +0.079] | 0.5896 |
| image_bioclip | pipeline | macro_f1 | +0.024 [-0.041, +0.090] | 0.4532 |
| image_bioclip | pipeline | recall_post_moult | +0.067 [-0.036, +0.165] | 0.2000 |
| image_cnn | pipeline | accuracy | +0.022 [-0.037, +0.076] | 0.4492 |
| image_cnn | pipeline | macro_f1 | +0.010 [-0.053, +0.069] | 0.7636 |
| image_cnn | pipeline | recall_post_moult | -0.050 [-0.144, +0.042] | 0.3128 |
| image_cnn_iv | pipeline | accuracy | -0.048 [-0.102, +0.005] | 0.0816 |
| image_cnn_iv | pipeline | macro_f1 | -0.058 [-0.114, -0.003] | 0.0360 |
| image_cnn_iv | pipeline | recall_post_moult | -0.092 [-0.171, -0.009] | 0.0304 |
| oracle | pipeline | accuracy | +0.099 [+0.048, +0.152] | 0.0002 |
| oracle | pipeline | macro_f1 | +0.109 [+0.057, +0.163] | 0.0002 |
| oracle | pipeline | recall_post_moult | +0.158 [+0.078, +0.242] | 0.0004 |
| rfdetr[detbench] | pipeline | accuracy | +0.022 [-0.021, +0.064] | 0.3352 |
| rfdetr[detbench] | pipeline | macro_f1 | +0.017 [-0.030, +0.060] | 0.4732 |
| rfdetr[detbench] | pipeline | recall_post_moult | -0.012 [-0.085, +0.059] | 0.7896 |
| rtdetr[detbench] | pipeline | accuracy | +0.018 [-0.026, +0.060] | 0.4268 |
| rtdetr[detbench] | pipeline | macro_f1 | +0.019 [-0.026, +0.062] | 0.3960 |
| rtdetr[detbench] | pipeline | recall_post_moult | +0.025 [-0.040, +0.088] | 0.4776 |
| singleclass[detbench] | pipeline | accuracy | -0.040 [-0.078, -0.002] | 0.0408 |
| singleclass[detbench] | pipeline | macro_f1 | -0.033 [-0.072, +0.006] | 0.1020 |
| singleclass[detbench] | pipeline | recall_post_moult | +0.004 [-0.055, +0.065] | 0.9088 |
| tiled[detbench] | pipeline | accuracy | -0.046 [-0.091, -0.002] | 0.0452 |
| tiled[detbench] | pipeline | macro_f1 | -0.053 [-0.100, -0.005] | 0.0308 |
| tiled[detbench] | pipeline | recall_post_moult | -0.083 [-0.156, -0.009] | 0.0352 |
| yolo11m[detbench] | pipeline | accuracy | -0.048 [-0.094, +0.000] | 0.0572 |
| yolo11m[detbench] | pipeline | macro_f1 | -0.047 [-0.095, +0.005] | 0.0716 |
| yolo11m[detbench] | pipeline | recall_post_moult | -0.046 [-0.123, +0.035] | 0.2888 |
| yolo11n[detbench] | pipeline | accuracy | -0.046 [-0.086, -0.008] | 0.0204 |
| yolo11n[detbench] | pipeline | macro_f1 | -0.053 [-0.094, -0.012] | 0.0132 |
| yolo11n[detbench] | pipeline | recall_post_moult | -0.075 [-0.141, -0.009] | 0.0316 |
| yolo11s[detbench] | pipeline | accuracy | -0.024 [-0.067, +0.018] | 0.2904 |
| yolo11s[detbench] | pipeline | macro_f1 | -0.030 [-0.075, +0.016] | 0.2080 |
| yolo11s[detbench] | pipeline | recall_post_moult | -0.058 [-0.130, +0.016] | 0.1384 |
| bioclip_global[hybrid] | majority_baseline | accuracy | +0.054 [-0.016, +0.125] | 0.1404 |
| bioclip_global[hybrid] | majority_baseline | macro_f1 | +0.271 [+0.213, +0.326] | 0.0002 |
| bioclip_global[hybrid] | majority_baseline | recall_post_moult | +0.575 [+0.491, +0.658] | 0.0002 |
| bioclip_global_obs[hybrid] | majority_baseline | accuracy | +0.067 [-0.011, +0.143] | 0.0884 |
| bioclip_global_obs[hybrid] | majority_baseline | macro_f1 | +0.282 [+0.214, +0.345] | 0.0002 |
| bioclip_global_obs[hybrid] | majority_baseline | recall_post_moult | +0.575 [+0.473, +0.675] | 0.0002 |
| geometry__oracle[hybrid] | majority_baseline | accuracy | +0.136 [+0.064, +0.209] | 0.0002 |
| geometry__oracle[hybrid] | majority_baseline | macro_f1 | +0.356 [+0.299, +0.412] | 0.0002 |
| geometry__oracle[hybrid] | majority_baseline | recall_post_moult | +0.667 [+0.581, +0.751] | 0.0002 |
| geometry__rfdetr[hybrid] | majority_baseline | accuracy | +0.059 [-0.005, +0.122] | 0.0740 |
| geometry__rfdetr[hybrid] | majority_baseline | macro_f1 | +0.263 [+0.208, +0.315] | 0.0002 |
| geometry__rfdetr[hybrid] | majority_baseline | recall_post_moult | +0.496 [+0.419, +0.572] | 0.0002 |
| geometry__rtdetr[hybrid] | majority_baseline | accuracy | +0.054 [-0.011, +0.121] | 0.1060 |
| geometry__rtdetr[hybrid] | majority_baseline | macro_f1 | +0.265 [+0.212, +0.318] | 0.0002 |
| geometry__rtdetr[hybrid] | majority_baseline | recall_post_moult | +0.533 [+0.460, +0.605] | 0.0002 |
| geometry__yolo11n[hybrid] | majority_baseline | accuracy | -0.010 [-0.073, +0.055] | 0.7848 |
| geometry__yolo11n[hybrid] | majority_baseline | macro_f1 | +0.194 [+0.138, +0.248] | 0.0002 |
| geometry__yolo11n[hybrid] | majority_baseline | recall_post_moult | +0.433 [+0.358, +0.506] | 0.0002 |
| geometry_obs__oracle[hybrid] | majority_baseline | accuracy | +0.141 [+0.067, +0.219] | 0.0004 |
| geometry_obs__oracle[hybrid] | majority_baseline | macro_f1 | +0.358 [+0.294, +0.422] | 0.0002 |
| geometry_obs__oracle[hybrid] | majority_baseline | recall_post_moult | +0.650 [+0.553, +0.744] | 0.0002 |
| geometry_obs__rfdetr[hybrid] | majority_baseline | accuracy | +0.080 [+0.006, +0.152] | 0.0336 |
| geometry_obs__rfdetr[hybrid] | majority_baseline | macro_f1 | +0.285 [+0.215, +0.351] | 0.0002 |
| geometry_obs__rfdetr[hybrid] | majority_baseline | recall_post_moult | +0.517 [+0.414, +0.616] | 0.0002 |
| geometry_obs__rtdetr[hybrid] | majority_baseline | accuracy | +0.079 [+0.002, +0.155] | 0.0484 |
| geometry_obs__rtdetr[hybrid] | majority_baseline | macro_f1 | +0.292 [+0.224, +0.356] | 0.0002 |
| geometry_obs__rtdetr[hybrid] | majority_baseline | recall_post_moult | +0.575 [+0.474, +0.673] | 0.0002 |
| geometry_obs__yolo11n[hybrid] | majority_baseline | accuracy | -0.006 [-0.077, +0.064] | 0.8712 |
| geometry_obs__yolo11n[hybrid] | majority_baseline | macro_f1 | +0.186 [+0.116, +0.252] | 0.0002 |
| geometry_obs__yolo11n[hybrid] | majority_baseline | recall_post_moult | +0.383 [+0.282, +0.482] | 0.0002 |
| hybrid_full__oracle[hybrid] | majority_baseline | accuracy | +0.152 [+0.084, +0.222] | 0.0002 |
| hybrid_full__oracle[hybrid] | majority_baseline | macro_f1 | +0.372 [+0.317, +0.425] | 0.0002 |
| hybrid_full__oracle[hybrid] | majority_baseline | recall_post_moult | +0.683 [+0.604, +0.762] | 0.0002 |
| hybrid_full__rfdetr[hybrid] | majority_baseline | accuracy | +0.111 [+0.043, +0.177] | 0.0004 |
| hybrid_full__rfdetr[hybrid] | majority_baseline | macro_f1 | +0.325 [+0.268, +0.378] | 0.0002 |
| hybrid_full__rfdetr[hybrid] | majority_baseline | recall_post_moult | +0.604 [+0.522, +0.683] | 0.0002 |
| hybrid_full__rtdetr[hybrid] | majority_baseline | accuracy | +0.077 [+0.008, +0.146] | 0.0296 |
| hybrid_full__rtdetr[hybrid] | majority_baseline | macro_f1 | +0.292 [+0.237, +0.345] | 0.0002 |
| hybrid_full__rtdetr[hybrid] | majority_baseline | recall_post_moult | +0.588 [+0.511, +0.661] | 0.0002 |
| hybrid_full__yolo11n[hybrid] | majority_baseline | accuracy | +0.045 [-0.024, +0.115] | 0.2144 |
| hybrid_full__yolo11n[hybrid] | majority_baseline | macro_f1 | +0.258 [+0.200, +0.315] | 0.0002 |
| hybrid_full__yolo11n[hybrid] | majority_baseline | recall_post_moult | +0.542 [+0.460, +0.622] | 0.0002 |
| hybrid_full_obs__oracle[hybrid] | majority_baseline | accuracy | +0.186 [+0.113, +0.257] | 0.0002 |
| hybrid_full_obs__oracle[hybrid] | majority_baseline | macro_f1 | +0.407 [+0.347, +0.462] | 0.0002 |
| hybrid_full_obs__oracle[hybrid] | majority_baseline | recall_post_moult | +0.721 [+0.632, +0.806] | 0.0002 |
| hybrid_full_obs__rfdetr[hybrid] | majority_baseline | accuracy | +0.138 [+0.064, +0.208] | 0.0002 |
| hybrid_full_obs__rfdetr[hybrid] | majority_baseline | macro_f1 | +0.352 [+0.286, +0.411] | 0.0002 |
| hybrid_full_obs__rfdetr[hybrid] | majority_baseline | recall_post_moult | +0.621 [+0.523, +0.713] | 0.0002 |
| hybrid_full_obs__rtdetr[hybrid] | majority_baseline | accuracy | +0.077 [-0.005, +0.158] | 0.0680 |
| hybrid_full_obs__rtdetr[hybrid] | majority_baseline | macro_f1 | +0.298 [+0.231, +0.364] | 0.0002 |
| hybrid_full_obs__rtdetr[hybrid] | majority_baseline | recall_post_moult | +0.633 [+0.537, +0.726] | 0.0002 |
| hybrid_full_obs__yolo11n[hybrid] | majority_baseline | accuracy | +0.058 [-0.019, +0.133] | 0.1488 |
| hybrid_full_obs__yolo11n[hybrid] | majority_baseline | macro_f1 | +0.270 [+0.202, +0.335] | 0.0002 |
| hybrid_full_obs__yolo11n[hybrid] | majority_baseline | recall_post_moult | +0.546 [+0.444, +0.645] | 0.0002 |
| hybrid_global__oracle[hybrid] | majority_baseline | accuracy | +0.141 [+0.072, +0.212] | 0.0002 |
| hybrid_global__oracle[hybrid] | majority_baseline | macro_f1 | +0.362 [+0.307, +0.415] | 0.0002 |
| hybrid_global__oracle[hybrid] | majority_baseline | recall_post_moult | +0.683 [+0.602, +0.762] | 0.0002 |
| hybrid_global__rfdetr[hybrid] | majority_baseline | accuracy | +0.075 [+0.006, +0.144] | 0.0332 |
| hybrid_global__rfdetr[hybrid] | majority_baseline | macro_f1 | +0.289 [+0.231, +0.344] | 0.0002 |
| hybrid_global__rfdetr[hybrid] | majority_baseline | recall_post_moult | +0.571 [+0.490, +0.651] | 0.0002 |
| hybrid_global__rtdetr[hybrid] | majority_baseline | accuracy | +0.056 [-0.015, +0.128] | 0.1332 |
| hybrid_global__rtdetr[hybrid] | majority_baseline | macro_f1 | +0.274 [+0.216, +0.329] | 0.0002 |
| hybrid_global__rtdetr[hybrid] | majority_baseline | recall_post_moult | +0.588 [+0.511, +0.660] | 0.0002 |
| hybrid_global__yolo11n[hybrid] | majority_baseline | accuracy | +0.024 [-0.045, +0.097] | 0.5256 |
| hybrid_global__yolo11n[hybrid] | majority_baseline | macro_f1 | +0.237 [+0.177, +0.296] | 0.0002 |
| hybrid_global__yolo11n[hybrid] | majority_baseline | recall_post_moult | +0.521 [+0.433, +0.606] | 0.0002 |
| hybrid_global_obs__oracle[hybrid] | majority_baseline | accuracy | +0.155 [+0.077, +0.235] | 0.0012 |
| hybrid_global_obs__oracle[hybrid] | majority_baseline | macro_f1 | +0.378 [+0.313, +0.440] | 0.0002 |
| hybrid_global_obs__oracle[hybrid] | majority_baseline | recall_post_moult | +0.708 [+0.616, +0.797] | 0.0002 |
| hybrid_global_obs__rfdetr[hybrid] | majority_baseline | accuracy | +0.080 [+0.005, +0.155] | 0.0364 |
| hybrid_global_obs__rfdetr[hybrid] | majority_baseline | macro_f1 | +0.290 [+0.222, +0.355] | 0.0002 |
| hybrid_global_obs__rfdetr[hybrid] | majority_baseline | recall_post_moult | +0.550 [+0.448, +0.651] | 0.0002 |
| hybrid_global_obs__rtdetr[hybrid] | majority_baseline | accuracy | +0.056 [-0.023, +0.135] | 0.1664 |
| hybrid_global_obs__rtdetr[hybrid] | majority_baseline | macro_f1 | +0.272 [+0.202, +0.337] | 0.0002 |
| hybrid_global_obs__rtdetr[hybrid] | majority_baseline | recall_post_moult | +0.571 [+0.470, +0.669] | 0.0002 |
| hybrid_global_obs__yolo11n[hybrid] | majority_baseline | accuracy | +0.038 [-0.038, +0.115] | 0.3524 |
| hybrid_global_obs__yolo11n[hybrid] | majority_baseline | macro_f1 | +0.252 [+0.182, +0.318] | 0.0002 |
| hybrid_global_obs__yolo11n[hybrid] | majority_baseline | recall_post_moult | +0.533 [+0.431, +0.633] | 0.0002 |
| image_bioclip | majority_baseline | accuracy | +0.054 [-0.016, +0.125] | 0.1404 |
| image_bioclip | majority_baseline | macro_f1 | +0.271 [+0.213, +0.326] | 0.0002 |
| image_bioclip | majority_baseline | recall_post_moult | +0.575 [+0.491, +0.658] | 0.0002 |
| image_cnn | majority_baseline | accuracy | +0.059 [-0.000, +0.118] | 0.0588 |
| image_cnn | majority_baseline | macro_f1 | +0.256 [+0.197, +0.309] | 0.0002 |
| image_cnn | majority_baseline | recall_post_moult | +0.458 [+0.372, +0.546] | 0.0002 |
| image_cnn_iv | majority_baseline | accuracy | -0.011 [-0.075, +0.054] | 0.7624 |
| image_cnn_iv | majority_baseline | macro_f1 | +0.189 [+0.132, +0.245] | 0.0002 |
| image_cnn_iv | majority_baseline | recall_post_moult | +0.417 [+0.336, +0.502] | 0.0002 |
| oracle | majority_baseline | accuracy | +0.136 [+0.064, +0.209] | 0.0002 |
| oracle | majority_baseline | macro_f1 | +0.356 [+0.299, +0.412] | 0.0002 |
| oracle | majority_baseline | recall_post_moult | +0.667 [+0.581, +0.751] | 0.0002 |
| pipeline | majority_baseline | accuracy | +0.037 [-0.028, +0.104] | 0.2952 |
| pipeline | majority_baseline | macro_f1 | +0.246 [+0.191, +0.299] | 0.0002 |
| pipeline | majority_baseline | recall_post_moult | +0.508 [+0.431, +0.583] | 0.0002 |
| rfdetr[detbench] | majority_baseline | accuracy | +0.059 [-0.005, +0.122] | 0.0740 |
| rfdetr[detbench] | majority_baseline | macro_f1 | +0.263 [+0.208, +0.315] | 0.0002 |
| rfdetr[detbench] | majority_baseline | recall_post_moult | +0.496 [+0.419, +0.572] | 0.0002 |
| rtdetr[detbench] | majority_baseline | accuracy | +0.054 [-0.011, +0.121] | 0.1060 |
| rtdetr[detbench] | majority_baseline | macro_f1 | +0.265 [+0.212, +0.318] | 0.0002 |
| rtdetr[detbench] | majority_baseline | recall_post_moult | +0.533 [+0.460, +0.605] | 0.0002 |
| singleclass[detbench] | majority_baseline | accuracy | -0.003 [-0.075, +0.069] | 0.9696 |
| singleclass[detbench] | majority_baseline | macro_f1 | +0.213 [+0.157, +0.269] | 0.0002 |
| singleclass[detbench] | majority_baseline | recall_post_moult | +0.512 [+0.440, +0.585] | 0.0002 |
| tiled[detbench] | majority_baseline | accuracy | -0.010 [-0.074, +0.056] | 0.8136 |
| tiled[detbench] | majority_baseline | macro_f1 | +0.193 [+0.138, +0.249] | 0.0002 |
| tiled[detbench] | majority_baseline | recall_post_moult | +0.425 [+0.350, +0.506] | 0.0002 |
| yolo11m[detbench] | majority_baseline | accuracy | -0.011 [-0.080, +0.057] | 0.7772 |
| yolo11m[detbench] | majority_baseline | macro_f1 | +0.200 [+0.142, +0.254] | 0.0002 |
| yolo11m[detbench] | majority_baseline | recall_post_moult | +0.463 [+0.385, +0.538] | 0.0002 |
| yolo11n[detbench] | majority_baseline | accuracy | -0.010 [-0.073, +0.055] | 0.7848 |
| yolo11n[detbench] | majority_baseline | macro_f1 | +0.194 [+0.138, +0.248] | 0.0002 |
| yolo11n[detbench] | majority_baseline | recall_post_moult | +0.433 [+0.358, +0.506] | 0.0002 |
| yolo11s[detbench] | majority_baseline | accuracy | +0.013 [-0.049, +0.074] | 0.7000 |
| yolo11s[detbench] | majority_baseline | macro_f1 | +0.217 [+0.164, +0.266] | 0.0002 |
| yolo11s[detbench] | majority_baseline | recall_post_moult | +0.450 [+0.383, +0.517] | 0.0002 |
| rfdetr[detbench] | yolo11n[detbench] | accuracy | +0.069 [+0.027, +0.109] | 0.0016 |
| rfdetr[detbench] | yolo11n[detbench] | macro_f1 | +0.069 [+0.027, +0.111] | 0.0016 |
| rfdetr[detbench] | yolo11n[detbench] | recall_post_moult | +0.062 [+0.004, +0.124] | 0.0492 |
| oracle | rfdetr[detbench] | accuracy | +0.077 [+0.031, +0.123] | 0.0004 |
| oracle | rfdetr[detbench] | macro_f1 | +0.093 [+0.045, +0.140] | 0.0002 |
| oracle | rfdetr[detbench] | recall_post_moult | +0.171 [+0.097, +0.249] | 0.0002 |
| rfdetr[detbench] | image_bioclip | accuracy | +0.005 [-0.057, +0.067] | 0.9084 |
| rfdetr[detbench] | image_bioclip | macro_f1 | -0.008 [-0.075, +0.058] | 0.8128 |
| rfdetr[detbench] | image_bioclip | recall_post_moult | -0.079 [-0.185, +0.027] | 0.1584 |
| hybrid_full__rfdetr[hybrid] | rfdetr[detbench] | accuracy | +0.051 [+0.005, +0.098] | 0.0316 |
| hybrid_full__rfdetr[hybrid] | rfdetr[detbench] | macro_f1 | +0.062 [+0.014, +0.112] | 0.0116 |
| hybrid_full__rfdetr[hybrid] | rfdetr[detbench] | recall_post_moult | +0.108 [+0.036, +0.185] | 0.0040 |
| hybrid_full__rfdetr[hybrid] | image_bioclip | accuracy | +0.056 [+0.012, +0.100] | 0.0128 |
| hybrid_full__rfdetr[hybrid] | image_bioclip | macro_f1 | +0.054 [+0.008, +0.100] | 0.0224 |
| hybrid_full__rfdetr[hybrid] | image_bioclip | recall_post_moult | +0.029 [-0.045, +0.107] | 0.4732 |
| hybrid_full__rfdetr[hybrid] | hybrid_full__rtdetr[hybrid] | accuracy | +0.034 [+0.002, +0.066] | 0.0464 |
| hybrid_full__rfdetr[hybrid] | hybrid_full__rtdetr[hybrid] | macro_f1 | +0.032 [-0.002, +0.066] | 0.0652 |
| hybrid_full__rfdetr[hybrid] | hybrid_full__rtdetr[hybrid] | recall_post_moult | +0.017 [-0.037, +0.072] | 0.5972 |
| hybrid_full__oracle[hybrid] | hybrid_full__rfdetr[hybrid] | accuracy | +0.042 [+0.011, +0.073] | 0.0080 |
| hybrid_full__oracle[hybrid] | hybrid_full__rfdetr[hybrid] | macro_f1 | +0.047 [+0.015, +0.081] | 0.0040 |
| hybrid_full__oracle[hybrid] | hybrid_full__rfdetr[hybrid] | recall_post_moult | +0.079 [+0.030, +0.131] | 0.0028 |
| hybrid_full__oracle[hybrid] | oracle | accuracy | +0.016 [-0.025, +0.059] | 0.4640 |
| hybrid_full__oracle[hybrid] | oracle | macro_f1 | +0.017 [-0.025, +0.059] | 0.4360 |
| hybrid_full__oracle[hybrid] | oracle | recall_post_moult | +0.017 [-0.042, +0.076] | 0.6340 |
| oracle | hybrid_full__rfdetr[hybrid] | accuracy | +0.026 [-0.024, +0.076] | 0.3304 |
| oracle | hybrid_full__rfdetr[hybrid] | macro_f1 | +0.031 [-0.022, +0.084] | 0.2516 |
| oracle | hybrid_full__rfdetr[hybrid] | recall_post_moult | +0.062 [-0.019, +0.148] | 0.1444 |
