"""Generic ensembling and ordinal post-processing over OOF probabilities.

Any model that runs the frozen CV and writes the probability contract
(``outputs/oof/<model>/oof_probs.npy`` + ``test_probs.npy``) plugs into
this package: soft voting, stacking and ordinal thresholds all operate on
those matrices only, so the same code serves the torch MLP, the SVM and
future models.  Ordinal thresholds and class-wise multipliers are alternative
post-processing rules over the same probabilities.
"""

from .contract import (
    N_CLASSES,
    aggregate_oof_probs,
    average_test_probs,
    contract_dir,
    load_contract,
    save_contract,
)
from .evaluate import honest_row_cv
from .multipliers import (
    apply_multipliers,
    fit_multipliers,
    predict_with_multipliers,
    tune_multipliers,
)
from .ordinal import (
    apply_ordinal,
    expected_value,
    fit_ordinal,
    predict_with_thresholds,
    tune_thresholds,
)
from .stacking import StackingMetaModel
from .voting import soft_voting, tune_voting_weights

__all__ = [
    "N_CLASSES",
    "StackingMetaModel",
    "aggregate_oof_probs",
    "apply_multipliers",
    "apply_ordinal",
    "average_test_probs",
    "contract_dir",
    "expected_value",
    "fit_multipliers",
    "fit_ordinal",
    "honest_row_cv",
    "load_contract",
    "predict_with_multipliers",
    "predict_with_thresholds",
    "save_contract",
    "soft_voting",
    "tune_multipliers",
    "tune_thresholds",
    "tune_voting_weights",
]
