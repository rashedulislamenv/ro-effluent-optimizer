"""roopt: screening tools for reverse-osmosis treatment of industrial wastewater.

Tools
-----
* :mod:`roopt.simulator`  - steady-state single-stage RO model
* :mod:`roopt.surrogate`  - gradient-boosting surrogate trained on operating data
* :mod:`roopt.optimizer`  - minimum-energy set-point under effluent constraints
* :mod:`roopt.compliance` - effluent monitoring check against permit limits
* :mod:`roopt.cli`        - command-line interface to all of the above
"""

from .compliance import (
    ComplianceReport,
    ParameterLimit,
    check_compliance,
    load_limits,
    parse_limits,
)
from .optimizer import (
    OperatingPoint,
    OptimizationResult,
    optimize_setpoint,
    physics_evaluator,
    surrogate_evaluator,
)
from .simulator import (
    ROInputs,
    ROResult,
    osmotic_pressure_bar,
    simulate,
    simulate_table,
    temperature_correction_factor,
)
from .surrogate import FEATURES, TARGETS, SurrogateModel, train_surrogate

__version__ = "0.1.0"

__all__ = [
    "ComplianceReport",
    "FEATURES",
    "OperatingPoint",
    "OptimizationResult",
    "ParameterLimit",
    "ROInputs",
    "ROResult",
    "SurrogateModel",
    "TARGETS",
    "check_compliance",
    "load_limits",
    "optimize_setpoint",
    "osmotic_pressure_bar",
    "parse_limits",
    "physics_evaluator",
    "simulate",
    "simulate_table",
    "surrogate_evaluator",
    "temperature_correction_factor",
    "train_surrogate",
]
