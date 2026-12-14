"""huijun: baseline-expression/mutation biomarker scorecards for GR_max, with honest validation.

Named in honor of Huijun. Research use only.
"""

__version__ = "0.2.1.8"

from .combo import coverage_inclusion_exclusion, run_method_y
from .cv import (AxisZ, bh_adjust, build_model, choose_mode, cv_scores, evaluate_drug, label_cutoff, make_specs)
from .data import (APOP, DEFAULT_DRUGS, DEFAULT_MUT_GENES, E2F, G2M, MIN_GENES, P53, canon, load_ccle_features,
                   load_gmt_axes, load_gr, load_mutation_matrix)
from .scorecard import (AxisScaler, FrozenScorecard, InsufficientDataError, fit_method_x, run_method_x,
                        split_cal_test)
from .cli import main

__all__ = [
    "__version__", "main", "canon",
    "E2F", "G2M", "APOP", "P53", "MIN_GENES", "DEFAULT_DRUGS", "DEFAULT_MUT_GENES",
    "load_gr", "load_gmt_axes", "load_ccle_features", "load_mutation_matrix",
    "AxisZ", "make_specs", "build_model", "label_cutoff", "choose_mode", "cv_scores", "evaluate_drug", "bh_adjust",
    "AxisScaler", "FrozenScorecard", "InsufficientDataError", "fit_method_x", "split_cal_test", "run_method_x",
    "coverage_inclusion_exclusion", "run_method_y",
]
