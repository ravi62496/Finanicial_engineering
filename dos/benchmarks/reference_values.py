"""Published Benchmark Reference Values for Optimal Stopping.
Becker, Cheridito, Jentzen (JMLR 2019), Andersen & Broadie (2004), Broadie & Cao (2008).
NOTE: These benchmark values appear ONLY here and in tests/ and comparison tables;
they are never accessed or hardcoded into the pricing algorithms.
"""
from typing import Dict, Tuple, Union

# Andersen & Broadie (2004) binomial lattice benchmarks for d=2, 3
# Broadie & Cao (2008) 95% confidence intervals for d=5
REFERENCE_VALUES: Dict[Tuple[int, float], Union[float, Tuple[float, float]]] = {
    # d = 2 (Andersen & Broadie 2004 binomial lattice)
    (2, 90.0): 8.075,
    (2, 100.0): 13.902,
    (2, 110.0): 21.345,

    # d = 3 (Andersen & Broadie 2004 binomial lattice)
    (3, 90.0): 11.29,
    (3, 100.0): 18.69,
    (3, 110.0): 27.58,

    # d = 5 (Broadie & Cao 2008 95% confidence intervals)
    (5, 90.0): (16.620, 16.653),
    (5, 100.0): (26.115, 26.164),
    (5, 110.0): (36.710, 36.798),
}

# Becker, Cheridito, Jentzen (JMLR 2019, Table 1, page 16) - Symmetric Max-Call:
PAPER_TABLE1_VALUES: Dict[Tuple[int, float], Dict[str, Union[float, Tuple[float, float]]]] = {
    (2, 90.0): {"L": 8.072, "t_L": 28.7, "U": 8.075, "t_U": 25.4, "point": 8.074, "CI": (8.060, 8.081), "ref": 8.075},
    (2, 100.0): {"L": 13.895, "t_L": 28.7, "U": 13.903, "t_U": 25.3, "point": 13.899, "CI": (13.880, 13.910), "ref": 13.902},
    (2, 110.0): {"L": 21.353, "t_L": 28.4, "U": 21.346, "t_U": 25.3, "point": 21.349, "CI": (21.336, 21.354), "ref": 21.345},
    (3, 90.0): {"L": 11.290, "t_L": 28.8, "U": 11.283, "t_U": 26.3, "point": 11.287, "CI": (11.276, 11.290), "ref": 11.29},
    (3, 100.0): {"L": 18.690, "t_L": 28.9, "U": 18.691, "t_U": 26.4, "point": 18.690, "CI": (18.673, 18.699), "ref": 18.69},
    (3, 110.0): {"L": 27.564, "t_L": 27.6, "U": 27.581, "t_U": 26.3, "point": 27.573, "CI": (27.545, 27.591), "ref": 27.58},
    (5, 90.0): {"L": 16.648, "t_L": 27.6, "U": 16.640, "t_U": 28.4, "point": 16.644, "CI": (16.633, 16.648), "ref_ci": (16.620, 16.653)},
    (5, 100.0): {"L": 26.156, "t_L": 28.1, "U": 26.162, "t_U": 28.3, "point": 26.159, "CI": (26.138, 26.174), "ref_ci": (26.115, 26.164)},
    (5, 110.0): {"L": 36.766, "t_L": 27.7, "U": 36.777, "t_U": 28.4, "point": 36.772, "CI": (36.745, 36.789), "ref_ci": (36.710, 36.798)},
    (10, 100.0): {"L": 38.321, "t_L": 30.5, "U": 38.353, "t_U": 34.0, "point": 38.337, "CI": (38.300, 38.367), "gap_rel": 0.00083},
    (20, 100.0): {"L": 51.571, "t_L": 37.5, "U": 51.765, "t_U": 44.3, "point": 51.668, "CI": (51.549, 51.803), "gap_rel": 0.00376},
    (30, 100.0): {"L": 59.498, "t_L": 45.5, "U": 59.820, "t_U": 56.3, "point": 59.659, "CI": (59.476, 59.872), "gap_rel": 0.00541},
    (50, 100.0): {"L": 69.582, "t_L": 59.1, "U": 69.889, "t_U": 79.3, "point": 69.736, "CI": (69.560, 69.945), "gap_rel": 0.00441},
    (100, 100.0): {"L": 83.380, "t_L": 95.9, "U": 83.787, "t_U": 147.7, "point": 83.584, "CI": (83.357, 83.862), "gap_rel": 0.00488},
}

# Becker, Cheridito, Jentzen (JMLR 2019, Table 2, page 17) - Asymmetric Volatility Max-Call:
# For d <= 5: sigma_i = 0.08 + 0.32 * (i - 1) / (d - 1)
# For d > 5: sigma_i = 0.10 + i / (2d)
PAPER_TABLE2_VALUES: Dict[Tuple[int, float], Dict[str, Union[float, Tuple[float, float]]]] = {
    (2, 100.0): {"L": 19.802, "t_L": 27.0, "U": 19.813, "t_U": 25.5, "point": 19.808, "CI": (19.772, 19.829), "gap_rel": 0.00056},
    (3, 100.0): {"L": 26.680, "t_L": 27.5, "U": 26.684, "t_U": 26.4, "point": 26.682, "CI": (26.648, 26.701), "gap_rel": 0.00015},
    (5, 100.0): {"L": 37.976, "t_L": 27.5, "U": 37.995, "t_U": 28.6, "point": 37.985, "CI": (37.940, 38.014), "gap_rel": 0.00050},
    (10, 100.0): {"L": 104.692, "t_L": 30.9, "U": 104.791, "t_U": 34.2, "point": 104.741, "CI": (104.603, 104.864), "gap_rel": 0.00095},
    (20, 100.0): {"L": 149.587, "t_L": 38.2, "U": 149.970, "t_U": 45.2, "point": 149.779, "CI": (149.480, 150.053), "gap_rel": 0.00256},
    (30, 100.0): {"L": 181.275, "t_L": 46.4, "U": 181.898, "t_U": 57.5, "point": 181.586, "CI": (181.155, 182.033), "gap_rel": 0.00344},
    (50, 100.0): {"L": 227.386, "t_L": 60.7, "U": 228.386, "t_U": 81.0, "point": 227.886, "CI": (227.247, 228.605), "gap_rel": 0.00440},
    (100, 100.0): {"L": 302.090, "t_L": 98.2, "U": 303.441, "t_U": 151.2, "point": 302.765, "CI": (301.924, 303.843), "gap_rel": 0.00447},
}

# Becker, Cheridito, Jentzen (JMLR 2019, Section 4.1) / Broadie & Cao (2008) - Basket Put:
# d = 5, s0 = 100, K = 100, r = 0, delta = 0, sigma = 0.20, T = 3, N = 9 dates
# Payoff: (K - (1/d) * sum S^i)^+
PAPER_BASKET_PUT_VALUES: Dict[str, Union[float, Tuple[float, float]]] = {
    "L": 2.148,
    "U": 2.157,
    "point": 2.1525,
    "CI": (2.145, 2.160),
}
# F = K = 100, B = 70, T = 1.0 (252 days), N = 12, c = 7/12, delta = 5%, Ti = 0.5, r = 0, sigma = 0.20
# Minimization problem: L_hat is Dual Lower Bound, U_hat is Policy Upper Bound
PAPER_TABLE3_VALUES: Dict[Tuple[int, float], Dict[str, Union[float, Tuple[float, float]]]] = {
    (2, 0.6): {"L": 98.235, "t_L": 24.9, "U": 98.252, "t_U": 204.1, "point": 98.243, "CI": (98.213, 98.263), "non_callable": 106.285},
    (2, 0.1): {"L": 97.634, "t_L": 24.9, "U": 97.634, "t_U": 198.8, "point": 97.634, "CI": (97.609, 97.646), "non_callable": 106.112},
    (3, 0.6): {"L": 96.930, "t_L": 26.0, "U": 96.936, "t_U": 212.9, "point": 96.933, "CI": (96.906, 96.948), "non_callable": 105.994},
    (3, 0.1): {"L": 95.244, "t_L": 26.2, "U": 95.244, "t_U": 211.4, "point": 95.244, "CI": (95.216, 95.258), "non_callable": 105.553},
    (5, 0.6): {"L": 94.865, "t_L": 41.0, "U": 94.880, "t_U": 239.2, "point": 94.872, "CI": (94.837, 94.894), "non_callable": 105.530},
    (5, 0.1): {"L": 90.807, "t_L": 41.1, "U": 90.812, "t_U": 238.4, "point": 90.810, "CI": (90.775, 90.828), "non_callable": 104.496},
    (10, 0.6): {"L": 91.568, "t_L": 71.3, "U": 91.629, "t_U": 300.9, "point": 91.599, "CI": (91.536, 91.645), "non_callable": 104.772},
    (10, 0.1): {"L": 83.110, "t_L": 71.7, "U": 83.137, "t_U": 301.8, "point": 83.123, "CI": (83.078, 83.153), "non_callable": 102.495},
}
