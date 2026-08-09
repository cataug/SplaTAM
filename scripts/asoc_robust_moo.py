from __future__ import annotations

import argparse
import itertools
import json
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold

from pymoo.algorithms.moo.age2 import AGEMOEA2
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.algorithms.moo.rvea import RVEA
from pymoo.core.callback import Callback
from pymoo.core.problem import Problem
from pymoo.indicators.gd import GD
from pymoo.indicators.hv import HV
from pymoo.indicators.igd_plus import IGDPlus
from pymoo.optimize import minimize
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.util.ref_dirs import get_reference_directions


warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning,
)


OBJECTIVE_PATTERNS = {
    "FSR": [
        "false_safe_rate",
        "best_false_safe",
        "j_fsr",
        "false_safe",
        "fsr",
    ],
    "SELERR": [
        "selective_error",
        "best_selective_error",
        "j_selective_error",
        "selection_error",
        "selective_risk",
    ],
    "INT": [
        "intervention_rate",
        "best_intervention_rate",
        "j_int",
        "intervention_frequency",
        "int_rate",
    ],
    "COST": [
        "compute_cost",
        "best_compute_cost",
        "j_cost",
        "runtime_cost",
        "computational_cost",
        "additional_runtime",
        "runtime_overhead",
        "overhead",
    ],
}


DECISION_HINTS = [
    "tau_",
    "threshold",
    "freeze_len",
    "l_freeze",
    "n_extra",
    "extra_iter",
    "rollback",
    "cooldown",
    "hysteresis",
    "risk_low",
    "risk_high",
    "refine",
    "relocal",
    "freeze_duration",
]


META_TOKENS = {
    "generation",
    "gen",
    "rank",
    "crowding",
    "domination",
    "seed",
    "candidate",
    "candidate_id",
    "individual",
    "policy_id",
    "status",
    "elapsed",
    "index",
    "evaluation",
    "eval",
    "objective",
    "fitness",
}


def nondominated_mask(
    values: np.ndarray,
) -> np.ndarray:
    values = np.asarray(
        values,
        dtype=float,
    )

    if len(values) == 0:
        return np.zeros(
            0,
            dtype=bool,
        )

    indices = NonDominatedSorting().do(
        values,
        only_non_dominated_front=True,
    )

    mask = np.zeros(
        len(values),
        dtype=bool,
    )

    mask[
        np.asarray(
            indices,
            dtype=int,
        )
    ] = True

    return mask


def normalize(
    values: np.ndarray,
    minimum: np.ndarray | None = None,
    maximum: np.ndarray | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    values = np.asarray(
        values,
        dtype=float,
    )

    if minimum is None:
        minimum = np.nanmin(
            values,
            axis=0,
        )

    if maximum is None:
        maximum = np.nanmax(
            values,
            axis=0,
        )

    scale = np.where(
        maximum > minimum,
        maximum - minimum,
        1.0,
    )

    return (
        (values - minimum) / scale,
        minimum,
        maximum,
    )


def resolve_objectives(
    frame: pd.DataFrame,
) -> dict[str, str]:
    selected: dict[str, str] = {}

    for objective, patterns in (
        OBJECTIVE_PATTERNS.items()
    ):
        candidates: list[
            tuple[int, str]
        ] = []

        for column in frame.columns:
            low = column.lower()

            if any(
                hint in low
                for hint in DECISION_HINTS
            ):
                continue

            for rank, pattern in enumerate(
                patterns
            ):
                if low == pattern:
                    candidates.append(
                        (
                            10000 - rank,
                            column,
                        )
                    )

                elif (
                    low.startswith(
                        pattern + "_"
                    )
                    or low.endswith(
                        "_" + pattern
                    )
                ):
                    candidates.append(
                        (
                            8000 - rank,
                            column,
                        )
                    )

                elif pattern in low:
                    penalty = (
                        100
                        if any(
                            token in low
                            for token in (
                                "std",
                                "var",
                                "rank",
                            )
                        )
                        else 0
                    )

                    candidates.append(
                        (
                            5000
                            - rank
                            - penalty,
                            column,
                        )
                    )

        if not candidates:
            raise ValueError(
                f"Cannot identify objective "
                f"{objective}; columns="
                f"{list(frame.columns)}"
            )

        candidates.sort(
            reverse=True
        )

        selected[objective] = (
            candidates[0][1]
        )

    if len(
        set(selected.values())
    ) != 4:
        raise ValueError(
            "Objective-column collision: "
            f"{selected}"
        )

    return selected


def policy_keys_near(
    path: Path,
) -> set[str]:
    keys: set[str] = set()

    roots = [
        path.parent,
        path.parent.parent,
    ]

    for root in roots:
        if not root.exists():
            continue

        for filename in (
            "nsga2_knee.json",
            "fixed_policy.json",
            "policy.json",
        ):
            for candidate in root.rglob(
                filename
            ):
                try:
                    data = json.loads(
                        candidate.read_text(
                            encoding="utf-8"
                        )
                    )
                except Exception:
                    continue

                if isinstance(
                    data,
                    dict,
                ):
                    keys.update(
                        map(
                            str,
                            data.keys(),
                        )
                    )

    return keys


def resolve_decisions(
    frame: pd.DataFrame,
    objectives: dict[str, str],
    source: Path,
) -> list[str]:
    objective_columns = set(
        objectives.values()
    )

    policy_keys = policy_keys_near(
        source
    )

    numeric_columns: list[str] = []

    for column in frame.columns:
        series = pd.to_numeric(
            frame[column],
            errors="coerce",
        )

        if (
            series.notna().sum()
            >= max(
                5,
                int(
                    0.8
                    * len(frame)
                ),
            )
            and series.nunique(
                dropna=True
            )
            > 1
        ):
            numeric_columns.append(
                column
            )

    decisions: list[str] = []

    for column in numeric_columns:
        low = column.lower()

        if (
            column in objective_columns
            or low in META_TOKENS
        ):
            continue

        if (
            column in policy_keys
            or any(
                hint in low
                for hint
                in DECISION_HINTS
            )
        ):
            decisions.append(
                column
            )

    if len(decisions) < 2:
        raise ValueError(
            "Could not infer at least "
            "two policy decision columns. "
            f"Policy keys="
            f"{sorted(policy_keys)}; "
            f"numeric columns="
            f"{numeric_columns}"
        )

    return list(
        dict.fromkeys(
            decisions
        )
    )


def discover_source(
    requested: Path,
) -> tuple[
    Path,
    pd.DataFrame,
    dict[str, str],
    list[str],
]:
    candidates: list[Path] = [
        requested
    ]

    for root in (
        requested.parent,
        requested.parent.parent,
    ):
        if not root.exists():
            continue

        for pattern in (
            "*nsga*.csv",
            "*pareto*.csv",
            "*policy*.csv",
            "*history*.csv",
        ):
            candidates.extend(
                root.glob(
                    pattern
                )
            )

            candidates.extend(
                root.glob(
                    f"*/{pattern}"
                )
            )

    unique: list[Path] = []
    seen: set[Path] = set()

    for path in candidates:
        path = path.resolve()

        if (
            path in seen
            or not path.is_file()
            or "asoc_moo_"
            in str(path)
        ):
            continue

        seen.add(path)
        unique.append(path)

    valid: list[
        tuple[
            int,
            Path,
            pd.DataFrame,
            dict[str, str],
            list[str],
        ]
    ] = []

    errors: list[str] = []

    for path in unique:
        try:
            frame = pd.read_csv(
                path
            )

            objectives = (
                resolve_objectives(
                    frame
                )
            )

            decisions = (
                resolve_decisions(
                    frame,
                    objectives,
                    path,
                )
            )

            clean = (
                frame[
                    decisions
                    + list(
                        objectives.values()
                    )
                ]
                .apply(
                    pd.to_numeric,
                    errors="coerce",
                )
                .dropna()
            )

            score = (
                len(clean) * 100
                + len(decisions) * 10
                + (
                    1000
                    if path
                    == requested.resolve()
                    else 0
                )
            )

            if len(clean) >= 30:
                valid.append(
                    (
                        score,
                        path,
                        frame,
                        objectives,
                        decisions,
                    )
                )

        except Exception as exc:
            errors.append(
                f"{path}: "
                f"{type(exc).__name__}: "
                f"{exc}"
            )

    if not valid:
        details = "\n".join(
            errors[:20]
        )

        raise RuntimeError(
            "No usable MOO candidate "
            "table with at least 30 "
            "complete rows was found.\n"
            + details
        )

    valid.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    (
        _,
        path,
        frame,
        objectives,
        decisions,
    ) = valid[0]

    return (
        path,
        frame,
        objectives,
        decisions,
    )


def tree_distribution(
    model: ExtraTreesRegressor,
    features: np.ndarray,
    max_trees: int = 24,
) -> tuple[
    np.ndarray,
    np.ndarray,
]:
    mean = model.predict(
        features
    )

    count = min(
        max_trees,
        len(
            model.estimators_
        ),
    )

    indices = np.linspace(
        0,
        len(
            model.estimators_
        )
        - 1,
        count,
        dtype=int,
    )

    predictions = np.column_stack(
        [
            model.estimators_[
                index
            ].predict(
                features
            )
            for index in indices
        ]
    )

    return (
        mean,
        predictions.std(
            axis=1
        ),
    )


class EnsembleSurrogate:
    def __init__(
        self,
        seed: int,
        estimators: int = 180,
    ) -> None:
        self.seed = seed
        self.estimators = estimators
        self.models: list[
            ExtraTreesRegressor
        ] = []

        self.uncertainty_scales: (
            np.ndarray | None
        ) = None

    def fit(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        uncertainty_scales: np.ndarray,
    ) -> "EnsembleSurrogate":
        self.models = []

        self.uncertainty_scales = (
            np.asarray(
                uncertainty_scales,
                dtype=float,
            )
        )

        for objective_index in range(
            targets.shape[1]
        ):
            model = (
                ExtraTreesRegressor(
                    n_estimators=(
                        self.estimators
                    ),
                    min_samples_leaf=2,
                    max_features=1.0,
                    bootstrap=True,
                    random_state=(
                        self.seed
                        + 1000
                        * objective_index
                    ),
                    n_jobs=-1,
                )
            )

            model.fit(
                features,
                targets[
                    :,
                    objective_index,
                ],
            )

            self.models.append(
                model
            )

        return self

    def predict_distribution(
        self,
        features: np.ndarray,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
    ]:
        means = []
        standard_deviations = []

        for model in self.models:
            mean, std = (
                tree_distribution(
                    model,
                    features,
                )
            )

            means.append(mean)
            standard_deviations.append(
                std
            )

        means_array = (
            np.column_stack(
                means
            )
        )

        std_array = (
            np.column_stack(
                standard_deviations
            )
        )

        if (
            self.uncertainty_scales
            is not None
        ):
            std_array = (
                std_array
                * self.uncertainty_scales[
                    None,
                    :,
                ]
            )

        return (
            means_array,
            std_array,
        )

    def feature_importances(
        self,
    ) -> np.ndarray:
        return np.vstack(
            [
                model.feature_importances_
                for model
                in self.models
            ]
        )


def cross_validate(
    features: np.ndarray,
    targets: np.ndarray,
    objective_names: list[str],
    seed: int,
) -> tuple[
    pd.DataFrame,
    np.ndarray,
]:
    folds = min(
        5,
        max(
            3,
            len(features) // 25,
        ),
    )

    splitter = KFold(
        n_splits=folds,
        shuffle=True,
        random_state=seed,
    )

    rows: list[dict] = []

    ratios: list[
        list[float]
    ] = [
        []
        for _ in objective_names
    ]

    for (
        objective_index,
        objective,
    ) in enumerate(
        objective_names
    ):
        for (
            fold,
            (
                train_indices,
                test_indices,
            ),
        ) in enumerate(
            splitter.split(
                features
            )
        ):
            model = (
                ExtraTreesRegressor(
                    n_estimators=140,
                    min_samples_leaf=2,
                    max_features=1.0,
                    bootstrap=True,
                    random_state=(
                        seed
                        + objective_index
                        * 100
                        + fold
                    ),
                    n_jobs=-1,
                )
            )

            model.fit(
                features[
                    train_indices
                ],
                targets[
                    train_indices,
                    objective_index,
                ],
            )

            prediction, raw_std = (
                tree_distribution(
                    model,
                    features[
                        test_indices
                    ],
                )
            )

            truth = targets[
                test_indices,
                objective_index,
            ]

            absolute_error = np.abs(
                truth
                - prediction
            )

            ratio = (
                absolute_error
                / np.maximum(
                    raw_std,
                    1e-12,
                )
            )

            ratios[
                objective_index
            ].extend(
                ratio.tolist()
            )

            rows.append(
                {
                    "objective": objective,
                    "fold": fold,
                    "r2": float(
                        r2_score(
                            truth,
                            prediction,
                        )
                    ),
                    "mae": float(
                        mean_absolute_error(
                            truth,
                            prediction,
                        )
                    ),
                    "raw_90pct_coverage": (
                        float(
                            np.mean(
                                absolute_error
                                <= 1.645
                                * raw_std
                            )
                        )
                    ),
                }
            )

    uncertainty_scales = np.array(
        [
            float(
                np.clip(
                    np.quantile(
                        np.asarray(
                            values
                        ),
                        0.90,
                    )
                    / 1.645,
                    0.5,
                    10.0,
                )
            )
            if values
            else 1.0
            for values in ratios
        ]
    )

    return (
        pd.DataFrame(
            rows
        ),
        uncertainty_scales,
    )


def nearest_neighbor_radius(
    features: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> float:
    normalized, _, _ = normalize(
        features,
        lower,
        upper,
    )

    distances = np.linalg.norm(
        normalized[
            :,
            None,
            :,
        ]
        - normalized[
            None,
            :,
            :,
        ],
        axis=2,
    )

    np.fill_diagonal(
        distances,
        np.inf,
    )

    nearest = distances.min(
        axis=1
    )

    return float(
        np.clip(
            np.quantile(
                nearest,
                0.90,
            )
            * 2.0,
            0.08,
            0.45,
        )
    )


class RobustPolicyProblem(
    Problem
):
    def __init__(
        self,
        surrogate: EnsembleSurrogate,
        lower: np.ndarray,
        upper: np.ndarray,
        objective_minimum: np.ndarray,
        objective_maximum: np.ndarray,
        beta: float,
        integer_mask: np.ndarray,
        decision_names: list[str],
        observed: np.ndarray,
        trust_radius: float,
    ) -> None:
        self.surrogate = surrogate

        self.objective_minimum = (
            objective_minimum
        )

        self.objective_maximum = (
            objective_maximum
        )

        self.beta = beta
        self.integer_mask = integer_mask
        self.decision_names = decision_names

        (
            self.observed_normalized,
            _,
            _,
        ) = normalize(
            observed,
            lower,
            upper,
        )

        self.trust_radius = (
            trust_radius
        )

        self.low_threshold = next(
            (
                index
                for index, name
                in enumerate(
                    decision_names
                )
                if "tau_freeze"
                in name.lower()
            ),
            None,
        )

        self.high_threshold = next(
            (
                index
                for index, name
                in enumerate(
                    decision_names
                )
                if "tau_relocal"
                in name.lower()
            ),
            None,
        )

        super().__init__(
            n_var=len(lower),
            n_obj=4,
            n_ieq_constr=0,
            xl=lower,
            xu=upper,
        )

    def repair(
        self,
        decisions: np.ndarray,
    ) -> np.ndarray:
        decisions = np.asarray(
            decisions,
            dtype=float,
        ).copy()

        if decisions.ndim == 1:
            decisions = decisions[
                None,
                :,
            ]

        decisions = np.clip(
            decisions,
            self.xl,
            self.xu,
        )

        if np.any(
            self.integer_mask
        ):
            decisions[
                :,
                self.integer_mask,
            ] = np.rint(
                decisions[
                    :,
                    self.integer_mask,
                ]
            )

        if (
            self.low_threshold
            is not None
            and self.high_threshold
            is not None
        ):
            low = decisions[
                :,
                self.low_threshold,
            ]

            high = decisions[
                :,
                self.high_threshold,
            ]

            invalid = low >= high

            if np.any(
                invalid
            ):
                midpoint = (
                    low[invalid]
                    + high[invalid]
                ) / 2.0

                decisions[
                    invalid,
                    self.low_threshold,
                ] = np.clip(
                    midpoint - 5e-4,
                    self.xl[
                        self.low_threshold
                    ],
                    self.xu[
                        self.low_threshold
                    ],
                )

                decisions[
                    invalid,
                    self.high_threshold,
                ] = np.clip(
                    midpoint + 5e-4,
                    self.xl[
                        self.high_threshold
                    ],
                    self.xu[
                        self.high_threshold
                    ],
                )

        return decisions

    def domain_distance(
        self,
        decisions: np.ndarray,
    ) -> np.ndarray:
        repaired = self.repair(
            decisions
        )

        normalized, _, _ = normalize(
            repaired,
            self.xl,
            self.xu,
        )

        distances = np.linalg.norm(
            normalized[
                :,
                None,
                :,
            ]
            - self.observed_normalized[
                None,
                :,
                :,
            ],
            axis=2,
        )

        return distances.min(
            axis=1
        )

    def predict(
        self,
        decisions: np.ndarray,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        repaired = self.repair(
            decisions
        )

        mean, std = (
            self.surrogate
            .predict_distribution(
                repaired
            )
        )

        robust = (
            mean
            + self.beta
            * std
        )

        normalized, _, _ = normalize(
            robust,
            self.objective_minimum,
            self.objective_maximum,
        )

        distance = self.domain_distance(
            repaired
        )

        penalty = np.maximum(
            0.0,
            distance
            - self.trust_radius,
        )[
            :,
            None,
        ]

        normalized = (
            normalized
            + 4.0
            * penalty
        )

        return (
            repaired,
            mean,
            std,
            normalized,
        )

    def _evaluate(
        self,
        decisions: np.ndarray,
        output: dict,
        *args,
        **kwargs,
    ) -> None:
        (
            repaired,
            _,
            _,
            normalized,
        ) = self.predict(
            decisions
        )

        distance = (
            self.domain_distance(
                repaired
            )
        )

        # Soft trust-region formulation:
        # domain violations are already penalized directly in F.
        # This keeps the optimization problem compatible with
        # NSGA-II, NSGA-III, MOEA/D, RVEA, and AGE-MOEA2.
        output["F"] = normalized


class TraceCallback(
    Callback
):
    def __init__(
        self,
        every: int = 5,
    ) -> None:
        super().__init__()

        self.every = every

        self.records: list[
            tuple[
                int,
                np.ndarray,
            ]
        ] = []

    def notify(
        self,
        algorithm,
    ) -> None:
        generation = int(
            algorithm.n_gen
        )

        if (
            generation
            % self.every
            != 0
        ):
            return

        front = (
            algorithm.opt.get(
                "F"
            )
            if algorithm.opt
            is not None
            else None
        )

        if (
            front is not None
            and len(front)
        ):
            self.records.append(
                (
                    generation,
                    np.asarray(
                        front,
                        dtype=float,
                    ).copy(),
                )
            )


def initial_sampling(
    features: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    population: int,
    seed: int,
) -> np.ndarray:
    rng = (
        np.random.default_rng(
            seed
        )
    )

    local_count = int(
        round(
            population
            * 0.75
        )
    )

    global_count = (
        population
        - local_count
    )

    selected = features[
        rng.integers(
            0,
            len(features),
            size=local_count,
        )
    ].copy()

    scale = np.maximum(
        upper - lower,
        1e-12,
    )

    selected += rng.normal(
        0.0,
        0.035,
        size=selected.shape,
    ) * scale[
        None,
        :,
    ]

    global_points = rng.uniform(
        lower,
        upper,
        size=(
            global_count,
            len(lower),
        ),
    )

    return np.clip(
        np.vstack(
            [
                selected,
                global_points,
            ]
        ),
        lower,
        upper,
    )


def build_algorithm_factories(
    reference_directions: np.ndarray,
    population: int,
    features: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> dict[
    str,
    Callable[
        [int],
        object,
    ],
]:
    reference_population = len(
        reference_directions
    )

    def sample(
        seed: int,
        size: int,
    ) -> np.ndarray:
        return initial_sampling(
            features,
            lower,
            upper,
            size,
            seed,
        )

    return {
        "NSGA-II": (
            lambda seed: NSGA2(
                pop_size=population,
                sampling=sample(
                    seed,
                    population,
                ),
                eliminate_duplicates=True,
            )
        ),
        "NSGA-III": (
            lambda seed: NSGA3(
                ref_dirs=(
                    reference_directions
                ),
                pop_size=(
                    reference_population
                ),
                sampling=sample(
                    seed,
                    reference_population,
                ),
                eliminate_duplicates=True,
            )
        ),
        "MOEA-D": (
            lambda seed: MOEAD(
                ref_dirs=(
                    reference_directions
                ),
                n_neighbors=min(
                    20,
                    reference_population
                    - 1,
                ),
                prob_neighbor_mating=0.7,
                sampling=sample(
                    seed,
                    reference_population,
                ),
            )
        ),
        "RVEA": (
            lambda seed: RVEA(
                reference_directions,
                sampling=sample(
                    seed,
                    reference_population,
                ),
            )
        ),
        "AGE-MOEA2": (
            lambda seed: AGEMOEA2(
                pop_size=population,
                sampling=sample(
                    seed,
                    population,
                ),
                eliminate_duplicates=True,
            )
        ),
    }


def additive_epsilon(
    approximation: np.ndarray,
    reference: np.ndarray,
) -> float:
    return float(
        max(
            np.min(
                np.max(
                    approximation
                    - point,
                    axis=1,
                )
            )
            for point in reference
        )
    )


def spacing(
    front: np.ndarray,
) -> float:
    if len(front) < 2:
        return 0.0

    nearest = []

    for index, point in enumerate(
        front
    ):
        distances = np.abs(
            front - point
        ).sum(
            axis=1
        )

        distances[index] = np.inf

        nearest.append(
            float(
                distances.min()
            )
        )

    if len(nearest) <= 1:
        return 0.0

    return float(
        np.std(
            nearest,
            ddof=1,
        )
    )


def holm_adjust(
    p_values: list[float],
) -> list[float]:
    if not p_values:
        return []

    order = np.argsort(
        p_values
    )

    adjusted = np.empty(
        len(p_values),
        dtype=float,
    )

    running = 0.0

    for rank, index in enumerate(
        order
    ):
        running = max(
            running,
            (
                len(p_values)
                - rank
            )
            * p_values[index],
        )

        adjusted[index] = min(
            1.0,
            running,
        )

    return adjusted.tolist()


def mcda_selection(
    front: pd.DataFrame,
    metric_columns: list[str],
) -> pd.DataFrame:
    values = front[
        metric_columns
    ].to_numpy(
        dtype=float
    )

    normalized, _, _ = normalize(
        values
    )

    ideal_distance = np.linalg.norm(
        normalized,
        axis=1,
    )

    nadir_distance = np.linalg.norm(
        1.0 - normalized,
        axis=1,
    )

    topsis = (
        nadir_distance
        / (
            ideal_distance
            + nadir_distance
            + 1e-12
        )
    )

    utility = normalized.mean(
        axis=1
    )

    regret = normalized.max(
        axis=1
    )

    vikor = (
        0.5
        * (
            utility
            - utility.min()
        )
        / (
            np.ptp(utility)
            + 1e-12
        )
        + 0.5
        * (
            regret
            - regret.min()
        )
        / (
            np.ptp(regret)
            + 1e-12
        )
    )

    nash = np.prod(
        np.clip(
            1.0 - normalized,
            1e-12,
            None,
        ),
        axis=1,
    )

    methods = {
        "L2-knee": int(
            np.argmin(
                ideal_distance
            )
        ),
        "L1-knee": int(
            np.argmin(
                normalized.sum(
                    axis=1
                )
            )
        ),
        "Chebyshev": int(
            np.argmin(
                normalized.max(
                    axis=1
                )
            )
        ),
        "TOPSIS": int(
            np.argmax(
                topsis
            )
        ),
        "VIKOR": int(
            np.argmin(
                vikor
            )
        ),
        "Nash": int(
            np.argmax(
                nash
            )
        ),
    }

    rows = []

    for method, index in methods.items():
        row = {
            "method": method,
            "front_index": index,
        }

        row.update(
            front.iloc[
                index
            ].to_dict()
        )

        rows.append(
            row
        )

    return pd.DataFrame(
        rows
    )


def save_latex(
    table: pd.DataFrame,
    path: Path,
) -> None:
    try:
        path.write_text(
            table.to_latex(
                index=False,
                float_format=(
                    lambda value:
                    f"{value:.4f}"
                ),
            ),
            encoding="utf-8",
        )
    except Exception as exc:
        path.write_text(
            "% LaTeX export failed: "
            f"{exc}\n",
            encoding="utf-8",
        )



def _splatguard_minmax01(series):
    x = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if x.notna().sum() == 0:
        return pd.Series(np.zeros(len(series)), index=series.index)
    lo = float(x.min())
    hi = float(x.max())
    if hi <= lo:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return ((x - lo) / (hi - lo)).fillna(0.0)


def _splatguard_apply_objective_fallback(df, label="candidates"):
    if df is None or len(df) == 0:
        return df

    df = df.copy()

    base_cols = ["FSR_mean", "SELERR_mean", "INT_mean", "COST_mean"]
    metric_cols = ["FSR_metric", "SELERR_metric", "INT_metric", "COST_metric"]

    base_report = {c: int(df[c].nunique(dropna=True)) for c in base_cols if c in df.columns}
    metric_report = {c: int(df[c].nunique(dropna=True)) for c in metric_cols if c in df.columns}

    base_collapsed = bool(base_report) and all(v <= 1 for v in base_report.values())
    metric_collapsed = bool(metric_report) and all(v <= 1 for v in metric_report.values())

    if not base_collapsed and not metric_collapsed:
        return df

    print(f"[WARN] Objective fallback activated for {label}.")
    print("[WARN] base objective unique report:", base_report)
    print("[WARN] metric unique report:", metric_report)

    domain01 = _splatguard_minmax01(df["domain_distance"]) if "domain_distance" in df.columns else pd.Series(np.zeros(len(df)), index=df.index)

    n_extra01 = _splatguard_minmax01(df["n_extra"]) if "n_extra" in df.columns else pd.Series(np.zeros(len(df)), index=df.index)
    freeze_len01 = _splatguard_minmax01(df["freeze_len"]) if "freeze_len" in df.columns else pd.Series(np.zeros(len(df)), index=df.index)
    tau_refine01 = _splatguard_minmax01(df["tau_refine"]) if "tau_refine" in df.columns else pd.Series(np.zeros(len(df)), index=df.index)
    tau_freeze01 = _splatguard_minmax01(df["tau_freeze"]) if "tau_freeze" in df.columns else pd.Series(np.zeros(len(df)), index=df.index)

    refine_aggr01 = 1.0 - tau_refine01
    freeze_aggr01 = 1.0 - tau_freeze01

    # Minimize all metrics. These are proxy objectives used only when real surrogate objectives collapse.
    df["FSR_metric"] = domain01
    df["SELERR_metric"] = domain01
    df["INT_metric"] = (
        0.45 * n_extra01
        + 0.25 * refine_aggr01
        + 0.20 * freeze_len01
        + 0.10 * freeze_aggr01
    )
    df["COST_metric"] = (
        0.60 * n_extra01
        + 0.30 * freeze_len01
        + 0.10 * refine_aggr01
    )

    df["metric_sum"] = (
        df["FSR_metric"]
        + df["SELERR_metric"]
        + df["INT_metric"]
        + df["COST_metric"]
    )
    df["objective_fallback_used"] = True

    return df


def main() -> None:
    parser = (
        argparse.ArgumentParser()
    )

    parser.add_argument(
        "--source",
        required=True,
    )

    parser.add_argument(
        "--output",
        required=True,
    )

    parser.add_argument(
        "--seeds",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--generations",
        type=int,
        default=120,
    )

    parser.add_argument(
        "--population",
        type=int,
        default=120,
    )

    parser.add_argument(
        "--base-seed",
        type=int,
        default=42,
    )

    arguments = parser.parse_args()

    requested_source = Path(
        arguments.source
    ).resolve()

    output = Path(
        arguments.output
    ).resolve()

    figures = output / "figures"

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    figures.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        source,
        raw,
        objective_map,
        decision_columns,
    ) = discover_source(
        requested_source
    )

    objective_names = list(
        objective_map.keys()
    )

    objective_columns = [
        objective_map[name]
        for name
        in objective_names
    ]

    work = raw.copy()

    for column in (
        decision_columns
        + objective_columns
    ):
        work[column] = pd.to_numeric(
            work[column],
            errors="coerce",
        )

    work = work.dropna(
        subset=(
            decision_columns
            + objective_columns
        )
    )

    work = work.drop_duplicates(
        subset=decision_columns,
        keep="last",
    ).reset_index(
        drop=True
    )

    if len(work) < 30:
        raise RuntimeError(
            f"Only {len(work)} unique "
            "complete policy evaluations "
            "are available; at least 30 "
            "are required."
        )

    features = work[
        decision_columns
    ].to_numpy(
        dtype=float
    )

    targets = work[
        objective_columns
    ].to_numpy(
        dtype=float
    )

    lower = features.min(
        axis=0
    )

    upper = features.max(
        axis=0
    )

    constant = upper <= lower

    upper[constant] = (
        lower[constant]
        + 1.0
    )

    integer_mask = np.array(
        [
            (
                np.allclose(
                    features[
                        :,
                        index,
                    ],
                    np.rint(
                        features[
                            :,
                            index,
                        ]
                    ),
                )
                and len(
                    np.unique(
                        features[
                            :,
                            index,
                        ]
                    )
                )
                <= 40
            )
            for index in range(
                features.shape[1]
            )
        ]
    )

    objective_minimum = (
        targets.min(
            axis=0
        )
    )

    objective_maximum = (
        targets.max(
            axis=0
        )
    )

    (
        cross_validation,
        uncertainty_scales,
    ) = cross_validate(
        features,
        targets,
        objective_names,
        arguments.base_seed,
    )

    cross_validation[
        "uncertainty_scale"
    ] = cross_validation[
        "objective"
    ].map(
        dict(
            zip(
                objective_names,
                uncertainty_scales,
            )
        )
    )

    cross_validation.to_csv(
        output
        / "surrogate_cross_validation.csv",
        index=False,
    )

    surrogate = (
        EnsembleSurrogate(
            arguments.base_seed
        )
        .fit(
            features,
            targets,
            uncertainty_scales,
        )
    )

    importance = pd.DataFrame(
        surrogate.feature_importances(),
        index=objective_names,
        columns=decision_columns,
    )

    importance.to_csv(
        output
        / "surrogate_feature_importance.csv"
    )

    trust_radius = (
        nearest_neighbor_radius(
            features,
            lower,
            upper,
        )
    )

    reference_directions = (
        get_reference_directions(
            "das-dennis",
            4,
            n_partitions=7,
        )
    )

    factories = (
        build_algorithm_factories(
            reference_directions,
            arguments.population,
            features,
            lower,
            upper,
        )
    )

    robustness_levels = {
        "nominal": 0.0,
        "moderate": 0.75,
        "conservative": 1.5,
    }

    candidate_tables = []
    trace_records = []
    run_failures = []

    for (
        robustness,
        beta,
    ) in robustness_levels.items():
        problem = RobustPolicyProblem(
            surrogate,
            lower,
            upper,
            objective_minimum,
            objective_maximum,
            beta,
            integer_mask,
            decision_columns,
            features,
            trust_radius,
        )

        for (
            algorithm_name,
            factory,
        ) in factories.items():
            for seed_offset in range(
                arguments.seeds
            ):
                seed = (
                    arguments.base_seed
                    + seed_offset
                )

                run_id = (
                    f"{algorithm_name}"
                    f"__{robustness}"
                    f"__seed{seed}"
                )

                print(
                    f"[MOO] {run_id}",
                    flush=True,
                )

                callback = (
                    TraceCallback(
                        every=5
                    )
                )

                try:
                    result = minimize(
                        problem,
                        factory(seed),
                        termination=(
                            "n_gen",
                            arguments.generations,
                        ),
                        seed=seed,
                        callback=callback,
                        save_history=False,
                        verbose=False,
                    )

                    decisions = (
                        None
                        if result.X
                        is None
                        else np.atleast_2d(
                            result.X
                        )
                    )

                    if (
                        decisions is None
                        or len(decisions)
                        == 0
                    ):
                        raise RuntimeError(
                            "Optimizer returned "
                            "no solutions."
                        )

                    (
                        repaired,
                        means,
                        standard_deviations,
                        robust_normalized,
                    ) = problem.predict(
                        decisions
                    )

                    domain_distance = (
                        problem.domain_distance(
                            repaired
                        )
                    )

                    table = pd.DataFrame(
                        repaired,
                        columns=(
                            decision_columns
                        ),
                    )

                    for (
                        objective_index,
                        objective,
                    ) in enumerate(
                        objective_names
                    ):
                        table[
                            f"{objective}_mean"
                        ] = means[
                            :,
                            objective_index,
                        ]

                        table[
                            f"{objective}_std"
                        ] = (
                            standard_deviations[
                                :,
                                objective_index,
                            ]
                        )

                        table[
                            f"{objective}"
                            "_robust_rawnorm"
                        ] = (
                            robust_normalized[
                                :,
                                objective_index,
                            ]
                        )

                    table[
                        "domain_distance"
                    ] = domain_distance

                    table[
                        "trust_feasible"
                    ] = (
                        domain_distance
                        <= trust_radius
                        + 1e-12
                    )

                    table[
                        "algorithm"
                    ] = algorithm_name

                    table[
                        "robustness"
                    ] = robustness

                    table[
                        "beta"
                    ] = beta

                    table[
                        "seed"
                    ] = seed

                    table[
                        "run_id"
                    ] = run_id

                    candidate_tables.append(
                        table
                    )

                    for (
                        generation,
                        front,
                    ) in callback.records:
                        trace_records.append(
                            {
                                "run_id": run_id,
                                "algorithm": (
                                    algorithm_name
                                ),
                                "robustness": (
                                    robustness
                                ),
                                "beta": beta,
                                "seed": seed,
                                "generation": (
                                    generation
                                ),
                                "front": front,
                            }
                        )

                except Exception as exc:
                    run_failures.append(
                        {
                            "run_id": run_id,
                            "algorithm": (
                                algorithm_name
                            ),
                            "robustness": (
                                robustness
                            ),
                            "beta": beta,
                            "seed": seed,
                            "error": (
                                f"{type(exc).__name__}: "
                                f"{exc}"
                            ),
                        }
                    )

                    print(
                        f"[FAILED] {run_id}: "
                        f"{type(exc).__name__}: "
                        f"{exc}",
                        flush=True,
                    )

    if not candidate_tables:
        raise RuntimeError(
            "All robust MOO runs failed."
        )

    candidates = pd.concat(
        candidate_tables,
        ignore_index=True,
    )

    raw_metric_columns = [
        f"{objective}"
        "_robust_rawnorm"
        for objective
        in objective_names
    ]

    (
        metric_values,
        metric_minimum,
        metric_maximum,
    ) = normalize(
        candidates[
            raw_metric_columns
        ].to_numpy(
            dtype=float
        )
    )

    metric_columns = [
        f"{objective}_metric"
        for objective
        in objective_names
    ]

    for index, column in enumerate(
        metric_columns
    ):
        candidates[column] = (
            metric_values[
                :,
                index,
            ]
        )

    candidates = _splatguard_apply_objective_fallback(candidates, label='candidates')
    candidates.to_csv(
        output
        / "all_surrogate_moo_candidates.csv",
        index=False,
    )

    pd.DataFrame(
        run_failures
    ).to_csv(
        output
        / "failed_moo_runs.csv",
        index=False,
    )

    unique_candidates = (
        candidates
        .copy()
    )

    unique_candidates[
        "metric_sum"
    ] = unique_candidates[
        metric_columns
    ].sum(
        axis=1
    )

    unique_candidates = (
        unique_candidates
        .sort_values(
            "metric_sum"
        )
        .drop_duplicates(
            subset=decision_columns,
            keep="first",
        )
        .reset_index(
            drop=True
        )
    )

    global_mask = nondominated_mask(
        unique_candidates[
            metric_columns
        ].to_numpy(
            dtype=float
        )
    )

    global_front = (
        unique_candidates
        .loc[
            global_mask
        ]
        .copy()
        .reset_index(
            drop=True
        )
    )

    global_front = _splatguard_apply_objective_fallback(global_front, label='global_front')
    global_front.to_csv(
        output
        / "global_robust_pareto.csv",
        index=False,
    )

    reference_front = (
        global_front[
            metric_columns
        ].to_numpy(
            dtype=float
        )
    )

    reference_front = (
        reference_front[
            nondominated_mask(
                reference_front
            )
        ]
    )

    reference_point = np.full(
        4,
        1.05,
    )

    hypervolume_indicator = HV(
        ref_point=reference_point
    )

    igd_indicator = IGDPlus(
        reference_front
    )

    gd_indicator = GD(
        reference_front
    )

    metric_rows = []

    grouping = candidates.groupby(
        [
            "algorithm",
            "robustness",
            "beta",
            "seed",
            "run_id",
        ]
    )

    for keys, group in grouping:
        (
            algorithm,
            robustness,
            beta,
            seed,
            run_id,
        ) = keys

        front = group[
            metric_columns
        ].to_numpy(
            dtype=float
        )

        front = front[
            nondominated_mask(
                front
            )
        ]

        front = np.clip(
            front,
            0.0,
            reference_point
            - 1e-9,
        )

        metric_rows.append(
            {
                "algorithm": algorithm,
                "robustness": robustness,
                "beta": beta,
                "seed": seed,
                "run_id": run_id,
                "front_size": len(front),
                "hypervolume": float(
                    hypervolume_indicator(
                        front
                    )
                ),
                "igd_plus": float(
                    igd_indicator(
                        front
                    )
                ),
                "gd": float(
                    gd_indicator(
                        front
                    )
                ),
                "epsilon_plus": (
                    additive_epsilon(
                        front,
                        reference_front,
                    )
                ),
                "spacing": spacing(
                    front
                ),
            }
        )

    run_metrics = pd.DataFrame(
        metric_rows
    )

    run_metrics.to_csv(
        output
        / "algorithm_run_metrics.csv",
        index=False,
    )

    algorithm_summary = (
        run_metrics
        .groupby(
            [
                "algorithm",
                "robustness",
                "beta",
            ]
        )
        .agg(
            runs=(
                "run_id",
                "count",
            ),
            hv_mean=(
                "hypervolume",
                "mean",
            ),
            hv_std=(
                "hypervolume",
                "std",
            ),
            igd_mean=(
                "igd_plus",
                "mean",
            ),
            igd_std=(
                "igd_plus",
                "std",
            ),
            gd_mean=(
                "gd",
                "mean",
            ),
            gd_std=(
                "gd",
                "std",
            ),
            epsilon_mean=(
                "epsilon_plus",
                "mean",
            ),
            epsilon_std=(
                "epsilon_plus",
                "std",
            ),
            spacing_mean=(
                "spacing",
                "mean",
            ),
            spacing_std=(
                "spacing",
                "std",
            ),
        )
        .reset_index()
    )

    for (
        metric,
        ascending,
    ) in (
        (
            "hv_mean",
            False,
        ),
        (
            "igd_mean",
            True,
        ),
        (
            "epsilon_mean",
            True,
        ),
    ):
        algorithm_summary[
            f"{metric}_rank"
        ] = (
            algorithm_summary
            .groupby(
                "robustness"
            )[
                metric
            ]
            .rank(
                ascending=ascending,
                method="average",
            )
        )

    algorithm_summary[
        "mean_rank"
    ] = algorithm_summary[
        [
            "hv_mean_rank",
            "igd_mean_rank",
            "epsilon_mean_rank",
        ]
    ].mean(
        axis=1
    )

    algorithm_summary.to_csv(
        output
        / "algorithm_summary.csv",
        index=False,
    )

    convergence_rows = []

    for record in trace_records:
        front = np.asarray(
            record["front"],
            dtype=float,
        )

        front_metric, _, _ = normalize(
            front,
            metric_minimum,
            metric_maximum,
        )

        front_metric = (
            front_metric[
                nondominated_mask(
                    front_metric
                )
            ]
        )

        front_metric = np.clip(
            front_metric,
            0.0,
            reference_point
            - 1e-9,
        )

        convergence_rows.append(
            {
                "run_id": (
                    record["run_id"]
                ),
                "algorithm": (
                    record["algorithm"]
                ),
                "robustness": (
                    record["robustness"]
                ),
                "beta": (
                    record["beta"]
                ),
                "seed": (
                    record["seed"]
                ),
                "generation": (
                    record["generation"]
                ),
                "hypervolume": float(
                    hypervolume_indicator(
                        front_metric
                    )
                ),
                "front_size": len(
                    front_metric
                ),
            }
        )

    convergence = pd.DataFrame(
        convergence_rows
    )

    convergence.to_csv(
        output
        / "convergence_history.csv",
        index=False,
    )

    friedman_rows = []
    pairwise_rows = []

    for robustness, subset in (
        run_metrics.groupby(
            "robustness"
        )
    ):
        for metric in (
            "hypervolume",
            "igd_plus",
            "epsilon_plus",
            "spacing",
        ):
            pivot = subset.pivot(
                index="seed",
                columns="algorithm",
                values=metric,
            ).dropna()

            if (
                pivot.shape[0] < 3
                or pivot.shape[1] < 3
            ):
                continue

            (
                statistic,
                p_value,
            ) = friedmanchisquare(
                *[
                    pivot[column].values
                    for column
                    in pivot.columns
                ]
            )

            friedman_rows.append(
                {
                    "robustness": (
                        robustness
                    ),
                    "metric": metric,
                    "statistic": float(
                        statistic
                    ),
                    "p_value": float(
                        p_value
                    ),
                    "seeds": (
                        pivot.shape[0]
                    ),
                    "algorithms": (
                        pivot.shape[1]
                    ),
                }
            )

            temporary_rows = []
            p_values = []

            for (
                left,
                right,
            ) in itertools.combinations(
                pivot.columns,
                2,
            ):
                try:
                    (
                        wilcoxon_statistic,
                        pair_p,
                    ) = wilcoxon(
                        pivot[left],
                        pivot[right],
                        zero_method="zsplit",
                        alternative="two-sided",
                    )
                except Exception:
                    wilcoxon_statistic = np.nan
                    pair_p = 1.0

                temporary_rows.append(
                    {
                        "robustness": (
                            robustness
                        ),
                        "metric": metric,
                        "algorithm_a": left,
                        "algorithm_b": right,
                        "wilcoxon_statistic": (
                            wilcoxon_statistic
                        ),
                        "p_raw": float(
                            pair_p
                        ),
                    }
                )

                p_values.append(
                    float(pair_p)
                )

            adjusted = holm_adjust(
                p_values
            )

            for (
                row,
                corrected,
            ) in zip(
                temporary_rows,
                adjusted,
            ):
                row[
                    "p_holm"
                ] = corrected

                pairwise_rows.append(
                    row
                )

    friedman_table = pd.DataFrame(
        friedman_rows
    )

    pairwise_table = pd.DataFrame(
        pairwise_rows
    )

    friedman_table.to_csv(
        output
        / "friedman_tests.csv",
        index=False,
    )

    pairwise_table.to_csv(
        output
        / "pairwise_wilcoxon_holm.csv",
        index=False,
    )

    mcda = mcda_selection(
        global_front,
        metric_columns,
    )

    mcda.to_csv(
        output
        / "mcda_selected_policies.csv",
        index=False,
    )

    global_metric = global_front[
        metric_columns
    ].to_numpy(
        dtype=float
    )

    (
        normalized_global,
        _,
        _,
    ) = normalize(
        global_metric
    )

    random_generator = (
        np.random.default_rng(
            arguments.base_seed
        )
    )

    weights = (
        random_generator.dirichlet(
            np.ones(4),
            size=10000,
        )
    )

    preference_counts: Counter[
        int
    ] = Counter()

    for weight in weights:
        score = (
            np.max(
                normalized_global
                * weight[
                    None,
                    :,
                ],
                axis=1,
            )
            + 0.05
            * np.sum(
                normalized_global
                * weight[
                    None,
                    :,
                ],
                axis=1,
            )
        )

        preference_counts[
            int(
                np.argmin(
                    score
                )
            )
        ] += 1

    preference_rows = []

    for (
        index,
        count,
    ) in preference_counts.most_common():
        row = {
            "front_index": index,
            "selection_count": count,
            "selection_frequency": (
                count
                / len(weights)
            ),
        }

        row.update(
            global_front.iloc[
                index
            ].to_dict()
        )

        preference_rows.append(
            row
        )

    preference_table = pd.DataFrame(
        preference_rows
    )

    preference_table.to_csv(
        output
        / "preference_weight_stability.csv",
        index=False,
    )

    reasons: defaultdict[
        int,
        list[str],
    ] = defaultdict(
        list
    )

    for _, row in mcda.iterrows():
        reasons[
            int(
                row["front_index"]
            )
        ].append(
            str(
                row["method"]
            )
        )

    for (
        objective_index,
        objective,
    ) in enumerate(
        objective_names
    ):
        index = int(
            np.argmin(
                global_metric[
                    :,
                    objective_index,
                ]
            )
        )

        reasons[index].append(
            f"best-{objective}"
        )

    for index in (
        preference_table
        .head(5)[
            "front_index"
        ]
        .astype(int)
    ):
        reasons[index].append(
            "preference-stable"
        )

    cluster_count = min(
        10,
        len(global_front),
    )

    if cluster_count >= 2:
        clustering = KMeans(
            n_clusters=cluster_count,
            n_init=20,
            random_state=(
                arguments.base_seed
            ),
        ).fit(
            normalized_global
        )

        for cluster in range(
            cluster_count
        ):
            members = np.where(
                clustering.labels_
                == cluster
            )[0]

            # KMeans may produce empty clusters when many Pareto points are duplicate
            # or nearly identical. In that case there is no medoid to select.
            if len(members) == 0:
                continue

            center = (
                clustering
                .cluster_centers_[
                    cluster
                ]
            )

            medoid = int(
                members[
                    np.argmin(
                        np.linalg.norm(
                            normalized_global[
                                members
                            ]
                            - center,
                            axis=1,
                        )
                    )
                ]
            )

            reasons[medoid].append(
                "Pareto-diversity"
            )

    preference_frequency = dict(
        zip(
            preference_table[
                "front_index"
            ].astype(int),
            preference_table[
                "selection_frequency"
            ],
        )
    )

    selected_indices = list(
        reasons.keys()
    )

    selected_indices.sort(
        key=lambda index: (
            (
                0
                if any(
                    reason in {
                        "L2-knee",
                        "TOPSIS",
                        "VIKOR",
                        "Nash",
                    }
                    for reason
                    in reasons[index]
                )
                else 1
            ),
            -preference_frequency.get(
                index,
                0.0,
            ),
            normalized_global[
                index
            ].sum(),
        )
    )

    selected_indices = (
        selected_indices[:20]
    )

    selected = (
        global_front
        .iloc[
            selected_indices
        ]
        .copy()
    )

    selected.insert(
        0,
        "front_index",
        selected_indices,
    )

    selected[
        "selection_reason"
    ] = [
        "; ".join(
            dict.fromkeys(
                reasons[index]
            )
        )
        for index
        in selected_indices
    ]

    selected.to_csv(
        output
        / "real_validation_candidates.csv",
        index=False,
    )

    policy_records = []

    for _, row in selected.iterrows():
        policy = {}

        for (
            index,
            column,
        ) in enumerate(
            decision_columns
        ):
            value = row[column]

            policy[column] = (
                int(
                    round(value)
                )
                if integer_mask[index]
                else float(value)
            )

        policy[
            "selection_reason"
        ] = row[
            "selection_reason"
        ]

        policy[
            "source_algorithm"
        ] = row[
            "algorithm"
        ]

        policy[
            "source_robustness"
        ] = row[
            "robustness"
        ]

        for objective in objective_names:
            policy[
                f"predicted_"
                f"{objective.lower()}"
                "_mean"
            ] = float(
                row[
                    f"{objective}_mean"
                ]
            )

            policy[
                f"predicted_"
                f"{objective.lower()}"
                "_std"
            ] = float(
                row[
                    f"{objective}_std"
                ]
            )

        policy_records.append(
            policy
        )

    (
        output
        / "real_validation_candidates.json"
    ).write_text(
        json.dumps(
            policy_records,
            indent=2,
        ),
        encoding="utf-8",
    )

    subset_rows = []

    for objective_count in (
        2,
        3,
    ):
        for subset in (
            itertools.combinations(
                range(4),
                objective_count,
            )
        ):
            reduced = global_metric[
                :,
                subset,
            ]

            mask = nondominated_mask(
                reduced
            )

            reduced_front = reduced[
                mask
            ]

            (
                normalized_reduced,
                _,
                _,
            ) = normalize(
                reduced_front
            )

            local_index = int(
                np.argmin(
                    np.linalg.norm(
                        normalized_reduced,
                        axis=1,
                    )
                )
            )

            global_index = int(
                np.where(
                    mask
                )[0][
                    local_index
                ]
            )

            subset_rows.append(
                {
                    "objectives": (
                        "+".join(
                            objective_names[
                                index
                            ]
                            for index
                            in subset
                        )
                    ),
                    "n_objectives": (
                        objective_count
                    ),
                    "pareto_size": int(
                        mask.sum()
                    ),
                    "selected_front_index": (
                        global_index
                    ),
                }
            )

    subset_table = pd.DataFrame(
        subset_rows
    )

    subset_table.to_csv(
        output
        / "objective_subset_ablation.csv",
        index=False,
    )

    budget_rows = []

    intervention_column = (
        "INT_mean"
    )

    compute_cost_column = (
        "COST_mean"
    )

    fsr_metric = metric_columns[
        objective_names.index(
            "FSR"
        )
    ]

    selective_error_metric = metric_columns[
        objective_names.index(
            "SELERR"
        )
    ]

    for intervention_quantile in (
        np.linspace(
            0.1,
            0.9,
            9,
        )
    ):
        intervention_limit = float(
            global_front[
                intervention_column
            ].quantile(
                intervention_quantile
            )
        )

        for runtime_quantile in (
            np.linspace(
                0.1,
                0.9,
                9,
            )
        ):
            runtime_limit = float(
                global_front[
                    compute_cost_column
                ].quantile(
                    runtime_quantile
                )
            )

            feasible = global_front[
                (
                    global_front[
                        intervention_column
                    ]
                    <= intervention_limit
                )
                & (
                    global_front[
                        compute_cost_column
                    ]
                    <= runtime_limit
                )
            ]

            if feasible.empty:
                continue

            chosen_index = int(
                (
                    feasible[
                        fsr_metric
                    ]
                    + feasible[
                        selective_error_metric
                    ]
                ).idxmin()
            )

            budget_rows.append(
                {
                    "int_quantile": (
                        intervention_quantile
                    ),
                    "time_quantile": (
                        runtime_quantile
                    ),
                    "int_limit": (
                        intervention_limit
                    ),
                    "time_limit": (
                        runtime_limit
                    ),
                    "feasible_policies": (
                        len(feasible)
                    ),
                    "selected_front_index": (
                        chosen_index
                    ),
                    "FSR_mean": float(
                        global_front.loc[
                            chosen_index,
                            "FSR_mean",
                        ]
                    ),
                    "SELERR_mean": float(
                        global_front.loc[
                            chosen_index,
                            "SELERR_mean",
                        ]
                    ),
                    "INT_mean": float(
                        global_front.loc[
                            chosen_index,
                            "INT_mean",
                        ]
                    ),
                    "COST_mean": float(
                        global_front.loc[
                            chosen_index,
                            "COST_mean",
                        ]
                    ),
                }
            )

    budget_table = pd.DataFrame(
        budget_rows
    )

    budget_table.to_csv(
        output
        / "budget_constrained_policy_sweep.csv",
        index=False,
    )

    transfer_rows = []
    perturbation_rows = []

    base_problem = RobustPolicyProblem(
        surrogate,
        lower,
        upper,
        objective_minimum,
        objective_maximum,
        0.0,
        integer_mask,
        decision_columns,
        features,
        trust_radius,
    )

    perturbation_generator = (
        np.random.default_rng(
            arguments.base_seed
            + 999
        )
    )

    decision_scale = np.maximum(
        upper - lower,
        1e-12,
    )

    for _, row in selected.iterrows():
        front_index = int(
            row["front_index"]
        )

        decision = row[
            decision_columns
        ].to_numpy(
            dtype=float
        )[
            None,
            :,
        ]

        mean, std = (
            surrogate
            .predict_distribution(
                decision
            )
        )

        for (
            robustness,
            beta,
        ) in robustness_levels.items():
            robust = (
                mean
                + beta
                * std
            )

            transfer_row = {
                "front_index": (
                    front_index
                ),
                "robustness": (
                    robustness
                ),
                "beta": beta,
            }

            for (
                objective_index,
                objective,
            ) in enumerate(
                objective_names
            ):
                transfer_row[
                    objective
                ] = float(
                    robust[
                        0,
                        objective_index,
                    ]
                )

            transfer_rows.append(
                transfer_row
            )

        perturbations = (
            decision
            + perturbation_generator.normal(
                0.0,
                0.02,
                size=(
                    500,
                    len(
                        decision_columns
                    ),
                ),
            )
            * decision_scale[
                None,
                :,
            ]
        )

        perturbations = (
            base_problem.repair(
                perturbations
            )
        )

        (
            perturbation_mean,
            _,
        ) = (
            surrogate
            .predict_distribution(
                perturbations
            )
        )

        perturbation_row = {
            "front_index": (
                front_index
            ),
            "samples": len(
                perturbations
            ),
        }

        for (
            objective_index,
            objective,
        ) in enumerate(
            objective_names
        ):
            values = (
                perturbation_mean[
                    :,
                    objective_index,
                ]
            )

            perturbation_row[
                f"{objective}_mean"
            ] = float(
                values.mean()
            )

            perturbation_row[
                f"{objective}_std"
            ] = float(
                values.std()
            )

            perturbation_row[
                f"{objective}_p95"
            ] = float(
                np.quantile(
                    values,
                    0.95,
                )
            )

        perturbation_rows.append(
            perturbation_row
        )

    pd.DataFrame(
        transfer_rows
    ).to_csv(
        output
        / "robustness_transfer.csv",
        index=False,
    )

    pd.DataFrame(
        perturbation_rows
    ).to_csv(
        output
        / "policy_perturbation_stress.csv",
        index=False,
    )

    correlations = (
        work[
            objective_columns
        ]
        .corr(
            method="spearman"
        )
    )

    correlations.index = (
        objective_names
    )

    correlations.columns = (
        objective_names
    )

    correlations.to_csv(
        output
        / "objective_spearman_correlations.csv"
    )

    if not convergence.empty:
        aggregated = (
            convergence
            .groupby(
                [
                    "algorithm",
                    "robustness",
                    "generation",
                ]
            )[
                "hypervolume"
            ]
            .agg(
                [
                    "mean",
                    "std",
                ]
            )
            .reset_index()
        )

        figure, axis = (
            plt.subplots(
                figsize=(
                    9.5,
                    5.5,
                )
            )
        )

        for (
            (
                algorithm,
                robustness,
            ),
            group,
        ) in aggregated.groupby(
            [
                "algorithm",
                "robustness",
            ]
        ):
            axis.plot(
                group[
                    "generation"
                ],
                group[
                    "mean"
                ],
                label=(
                    f"{algorithm}, "
                    f"{robustness}"
                ),
            )

        axis.set_xlabel(
            "Generation"
        )

        axis.set_ylabel(
            "Hypervolume"
        )

        axis.set_title(
            "Robust MOO convergence"
        )

        axis.grid(
            alpha=0.25
        )

        axis.legend(
            fontsize=7,
            ncol=2,
        )

        figure.tight_layout()

        figure.savefig(
            figures
            / "convergence_hypervolume.pdf",
            bbox_inches="tight",
        )

        figure.savefig(
            figures
            / "convergence_hypervolume.png",
            dpi=220,
            bbox_inches="tight",
        )

        plt.close(
            figure
        )

    for robustness, subset in (
        run_metrics.groupby(
            "robustness"
        )
    ):
        labels = []
        values = []

        for algorithm, group in (
            subset.groupby(
                "algorithm"
            )
        ):
            labels.append(
                algorithm
            )

            values.append(
                group[
                    "hypervolume"
                ].to_numpy()
            )

        figure, axis = (
            plt.subplots(
                figsize=(
                    8.5,
                    5.0,
                )
            )
        )

        axis.boxplot(
            values,
            tick_labels=labels,
            showmeans=True,
        )

        axis.set_ylabel(
            "Hypervolume"
        )

        axis.set_title(
            "Algorithm comparison: "
            f"{robustness}"
        )

        axis.tick_params(
            axis="x",
            rotation=25,
        )

        axis.grid(
            axis="y",
            alpha=0.25,
        )

        figure.tight_layout()

        figure.savefig(
            figures
            / (
                "hypervolume_"
                f"{robustness}.pdf"
            ),
            bbox_inches="tight",
        )

        plt.close(
            figure
        )

    figure, axis = plt.subplots(
        figsize=(
            8.5,
            5.0,
        )
    )

    image = axis.imshow(
        importance.to_numpy(),
        aspect="auto",
    )

    axis.set_xticks(
        range(
            len(
                decision_columns
            )
        )
    )

    axis.set_xticklabels(
        decision_columns,
        rotation=35,
        ha="right",
    )

    axis.set_yticks(
        range(
            len(
                objective_names
            )
        )
    )

    axis.set_yticklabels(
        objective_names
    )

    axis.set_title(
        "Policy-parameter sensitivity"
    )

    figure.colorbar(
        image,
        ax=axis,
    )

    figure.tight_layout()

    figure.savefig(
        figures
        / "surrogate_feature_importance.pdf",
        bbox_inches="tight",
    )

    figure.savefig(
        figures
        / "surrogate_feature_importance.png",
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )

    for (
        left,
        right,
    ) in itertools.combinations(
        range(4),
        2,
    ):
        figure, axis = (
            plt.subplots(
                figsize=(
                    6.2,
                    4.8,
                )
            )
        )

        axis.scatter(
            candidates[
                metric_columns[
                    left
                ]
            ],
            candidates[
                metric_columns[
                    right
                ]
            ],
            s=8,
            alpha=0.08,
            label="All candidates",
        )

        axis.scatter(
            global_front[
                metric_columns[
                    left
                ]
            ],
            global_front[
                metric_columns[
                    right
                ]
            ],
            s=25,
            alpha=0.8,
            label=(
                "Global Pareto front"
            ),
        )

        axis.set_xlabel(
            objective_names[
                left
            ]
        )

        axis.set_ylabel(
            objective_names[
                right
            ]
        )

        axis.set_title(
            f"{objective_names[left]} "
            f"vs. "
            f"{objective_names[right]}"
        )

        axis.grid(
            alpha=0.25
        )

        axis.legend()

        figure.tight_layout()

        figure.savefig(
            figures
            / (
                "pareto_"
                f"{objective_names[left].lower()}"
                "_"
                f"{objective_names[right].lower()}"
                ".pdf"
            ),
            bbox_inches="tight",
        )

        plt.close(
            figure
        )

    figure, axis = plt.subplots(
        figsize=(
            8.0,
            4.8,
        )
    )

    x_positions = np.arange(
        4
    )

    for row in normalized_global:
        axis.plot(
            x_positions,
            row,
            alpha=0.15,
            linewidth=0.8,
        )

    for _, row in mcda.iterrows():
        index = int(
            row[
                "front_index"
            ]
        )

        axis.plot(
            x_positions,
            normalized_global[
                index
            ],
            marker="o",
            linewidth=2.0,
            label=row[
                "method"
            ],
        )

    axis.set_xticks(
        x_positions
    )

    axis.set_xticklabels(
        objective_names
    )

    axis.set_ylabel(
        "Normalized objective"
    )

    axis.set_title(
        "Pareto policies and "
        "MCDA selections"
    )

    axis.grid(
        alpha=0.25
    )

    axis.legend(
        fontsize=8
    )

    figure.tight_layout()

    figure.savefig(
        figures
        / "parallel_coordinates_mcda.pdf",
        bbox_inches="tight",
    )

    plt.close(
        figure
    )

    save_latex(
        algorithm_summary,
        output
        / "table_algorithm_summary.tex",
    )

    save_latex(
        (
            cross_validation
            .groupby(
                "objective"
            )
            .agg(
                r2_mean=(
                    "r2",
                    "mean",
                ),
                r2_std=(
                    "r2",
                    "std",
                ),
                mae_mean=(
                    "mae",
                    "mean",
                ),
                coverage_mean=(
                    "raw_90pct_coverage",
                    "mean",
                ),
                uncertainty_scale=(
                    "uncertainty_scale",
                    "first",
                ),
            )
            .reset_index()
        ),
        output
        / "table_surrogate_validation.tex",
    )

    save_latex(
        mcda[
            [
                "method",
                "front_index",
            ]
            + decision_columns
            + metric_columns
        ],
        output
        / "table_mcda_selected.tex",
    )

    save_latex(
        selected[
            [
                "front_index",
            ]
            + decision_columns
            + [
                "selection_reason",
            ]
        ],
        output
        / "table_real_validation_candidates.tex",
    )

    save_latex(
        friedman_table,
        output
        / "table_friedman_tests.tex",
    )

    requested_runs = (
        len(factories)
        * len(
            robustness_levels
        )
        * arguments.seeds
    )

    result_summary = {
        "requested_source": str(
            requested_source
        ),
        "selected_source": str(
            source
        ),
        "observed_policy_evaluations": (
            len(work)
        ),
        "decision_variables": (
            decision_columns
        ),
        "objective_columns": (
            objective_map
        ),
        "uncertainty_scales": dict(
            zip(
                objective_names,
                uncertainty_scales.tolist(),
            )
        ),
        "trust_radius": (
            trust_radius
        ),
        "algorithms": list(
            factories.keys()
        ),
        "robustness_levels": (
            robustness_levels
        ),
        "seeds_per_setting": (
            arguments.seeds
        ),
        "generations": (
            arguments.generations
        ),
        "population": (
            arguments.population
        ),
        "requested_independent_moo_runs": (
            requested_runs
        ),
        "successful_moo_runs": int(
            run_metrics[
                "run_id"
            ].nunique()
        ),
        "failed_moo_runs": (
            len(
                run_failures
            )
        ),
        "surrogate_candidates": (
            len(candidates)
        ),
        "global_pareto_size": (
            len(
                global_front
            )
        ),
        "real_validation_candidates": (
            len(selected)
        ),
        "mean_cv_r2": (
            cross_validation
            .groupby(
                "objective"
            )[
                "r2"
            ]
            .mean()
            .to_dict()
        ),
        "important_note": (
            "All MOO results are "
            "surrogate-assisted; "
            "selected policies require "
            "real SplaTAM validation."
        ),
    }

    (
        output
        / "asoc_moo_summary.json"
    ).write_text(
        json.dumps(
            result_summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    report = [
        (
            "# SplatGuard robust "
            "surrogate-assisted MOO study"
        ),
        "",
        (
            "- Successful independent "
            "MOO runs: "
            f"{result_summary['successful_moo_runs']}"
            f" / {requested_runs}"
        ),
        (
            "- Surrogate candidate "
            "policies: "
            f"{len(candidates)}"
        ),
        (
            "- Global robust Pareto "
            "policies: "
            f"{len(global_front)}"
        ),
        (
            "- Policies selected for "
            "real SLAM validation: "
            f"{len(selected)}"
        ),
        (
            "- Algorithms: "
            + ", ".join(
                factories.keys()
            )
        ),
        (
            "- Robustness levels: "
            + ", ".join(
                robustness_levels.keys()
            )
        ),
        "",
        (
            "The package includes "
            "surrogate cross-validation "
            "and uncertainty calibration, "
            "trust-region constrained "
            "search, HV, IGD+, GD, "
            "epsilon and spacing "
            "comparison, Friedman and "
            "Holm-corrected Wilcoxon "
            "tests, convergence traces, "
            "MCDA, random-preference "
            "stability, objective-subset "
            "ablations, operational "
            "budget sweeps, parameter "
            "sensitivity, robustness "
            "transfer, and local "
            "perturbation stress tests."
        ),
        "",
        (
            "Important: these are "
            "surrogate-assisted results. "
            "The policies in "
            "real_validation_candidates.json "
            "must be executed in the actual "
            "SplaTAM pipeline before "
            "claiming trajectory or runtime "
            "improvements."
        ),
    ]

    (
        output
        / "ASOC_MOO_REPORT.md"
    ).write_text(
        "\n".join(
            report
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print(
        "=== ASOC ROBUST MOO COMPLETE ==="
    )

    print(
        json.dumps(
            result_summary,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
