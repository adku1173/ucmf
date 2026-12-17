"""Classical sparse solvers and their problem-independent helpers."""

from .ada_lfista import AdaLFISTA, NA_AdaLFISTA
from .ada_lfista_r import AdaLFISTAR, NA_AdaLFISTAR
from .ada_lfista_sw import AdaLFISTASW, NA_AdaLFISTASW
from .ada_lfista_swr import AdaLFISTASWR, NA_AdaLFISTASWR
from .callbacks import (
    IntermediateOutputCollector,
    IterationCallback,
    SolutionChangeStopper,
    StepParamCollector,
)
from .coherence import (
    diagonal_deviation,
    diagonal_scale,
    generalized_mutual_coherence,
    gram_matrix,
    mutual_coherence,
)
from .compile import compile_unrolled
from .ir_fista_b import IRFISTAB
from .ista import FISTA, ISTA

__all__ = [
    'AdaLFISTA',
    'AdaLFISTAR',
    'AdaLFISTASW',
    'AdaLFISTASWR',
    'FISTA',
    'ISTA',
    'IRFISTAB',
    'IntermediateOutputCollector',
    'IterationCallback',
    'NA_AdaLFISTA',
    'NA_AdaLFISTAR',
    'NA_AdaLFISTASW',
    'NA_AdaLFISTASWR',
    'SolutionChangeStopper',
    'StepParamCollector',
    'compile_unrolled',
    'diagonal_deviation',
    'diagonal_scale',
    'generalized_mutual_coherence',
    'gram_matrix',
    'mutual_coherence',
]
