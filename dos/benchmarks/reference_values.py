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

# Becker, Cheridito, Jentzen (JMLR 2019, Table 1, page 16) reported values:
# Format: (L_hat, t_L, U_hat, t_U, point_est, (ci_low, ci_high))
PAPER_TABLE1_VALUES: Dict[Tuple[int, float], Dict[str, Union[float, Tuple[float, float]]]] = {
    (2, 90.0): {
        "L": 8.072, "t_L": 28.7, "U": 8.075, "t_U": 25.4,
        "point": 8.074, "CI": (8.060, 8.081), "ref": 8.075
    },
    (2, 100.0): {
        "L": 13.895, "t_L": 28.7, "U": 13.903, "t_U": 25.3,
        "point": 13.899, "CI": (13.880, 13.910), "ref": 13.902
    },
    (2, 110.0): {
        "L": 21.353, "t_L": 28.4, "U": 21.346, "t_U": 25.3,
        "point": 21.349, "CI": (21.336, 21.354), "ref": 21.345
    },
    (3, 90.0): {
        "L": 11.290, "t_L": 28.8, "U": 11.283, "t_U": 26.3,
        "point": 11.287, "CI": (11.276, 11.290), "ref": 11.29
    },
    (3, 100.0): {
        "L": 18.690, "t_L": 28.9, "U": 18.691, "t_U": 26.4,
        "point": 18.690, "CI": (18.673, 18.699), "ref": 18.69
    },
    (3, 110.0): {
        "L": 27.564, "t_L": 27.6, "U": 27.581, "t_U": 26.3,
        "point": 27.573, "CI": (27.545, 27.591), "ref": 27.58
    },
    (5, 90.0): {
        "L": 16.648, "t_L": 27.6, "U": 16.640, "t_U": 28.4,
        "point": 16.644, "CI": (16.633, 16.648), "ref_ci": (16.620, 16.653)
    },
    (5, 100.0): {
        "L": 26.156, "t_L": 28.1, "U": 26.162, "t_U": 28.3,
        "point": 26.159, "CI": (26.138, 26.174), "ref_ci": (26.115, 26.164)
    },
    (5, 110.0): {
        "L": 36.766, "t_L": 27.7, "U": 36.777, "t_U": 28.4,
        "point": 36.772, "CI": (36.745, 36.789), "ref_ci": (36.710, 36.798)
    },
}
