from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class SimulatedPolicyResult:
    false_safe_rate: float
    selective_error: float
    intervention_rate: float
    compute_cost: float
    actions: np.ndarray


def simulate_policy(
    frame_df: pd.DataFrame,
    tau_refine: float,
    tau_freeze: float,
    freeze_len: int,
    n_extra: int,
) -> SimulatedPolicyResult:
    """Evaluate a policy without re-running SLAM.

    The action array is kept in exactly the same row order as ``frame_df`` even
    when run IDs or frame numbers are not contiguous.
    """
    work = frame_df.reset_index(drop=True).copy()
    work['_sg_position'] = np.arange(len(work), dtype=int)
    actions = np.full(len(work), 'accept', dtype=object)

    for _, group in work.groupby('run_id', sort=False):
        group = group.sort_values('frame_id')
        risks = pd.to_numeric(group['risk_tcn'], errors='coerce').fillna(0.0).to_numpy(dtype=float)
        positions = group['_sg_position'].to_numpy(dtype=int)
        freeze_until = -1
        for local_idx, (position, risk) in enumerate(zip(positions, risks)):
            if local_idx <= freeze_until:
                action = 'freeze'
            elif risk >= tau_freeze:
                action = 'freeze'
                freeze_until = local_idx + max(1, int(freeze_len)) - 1
            elif risk >= tau_refine and int(n_extra) > 0:
                action = 'refine'
            else:
                action = 'accept'
            actions[position] = action

    labels = pd.to_numeric(work['failure_label'], errors='coerce').fillna(0).astype(int).to_numpy()
    errors = (
        pd.to_numeric(work['trans_error_m'], errors='coerce')
        .replace([np.inf, -np.inf], np.nan)
        .fillna(10.0)
        .to_numpy(dtype=float)
    )
    accepted = actions == 'accept'
    refined = actions == 'refine'
    frozen = actions == 'freeze'
    failures = labels == 1
    false_safe = failures & accepted
    false_safe_rate = float(false_safe.sum() / max(1, failures.sum()))

    # Refinement retains coverage; frozen frames are rejected from the
    # selective trajectory proxy. The online experiment later measures ATE.
    covered = accepted | refined
    selective_error = float(errors[covered].mean()) if covered.any() else float(errors.mean() + 10.0)
    intervention_rate = float((~accepted).mean())

    # Dimensionless cost proxy: extra tracking iterations and the operational
    # cost of frozen frames. It is used only during validation optimization.
    compute_cost = float(
        (refined.sum() * max(0, int(n_extra)) + frozen.sum() * 0.25)
        / max(1, len(actions))
    )
    return SimulatedPolicyResult(
        false_safe_rate=false_safe_rate,
        selective_error=selective_error,
        intervention_rate=intervention_rate,
        compute_cost=compute_cost,
        actions=actions,
    )


def _evaluate_population(population: np.ndarray, validation_df: pd.DataFrame) -> np.ndarray:
    objectives = np.zeros((len(population), 4), dtype=np.float64)
    for index, individual in enumerate(population):
        tau_refine = float(np.clip(individual[0], 0.02, 0.90))
        tau_freeze = float(np.clip(max(tau_refine + 0.03, individual[1]), 0.08, 0.999))
        freeze_len = int(np.clip(round(individual[2]), 1, 20))
        n_extra = int(np.clip(round(individual[3]), 0, 30))
        result = simulate_policy(
            validation_df,
            tau_refine=tau_refine,
            tau_freeze=tau_freeze,
            freeze_len=freeze_len,
            n_extra=n_extra,
        )
        objectives[index] = [
            result.false_safe_rate,
            result.selective_error,
            result.intervention_rate,
            result.compute_cost,
        ]
    return objectives


def _dominates(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.all(a <= b) and np.any(a < b))


def _non_dominated_sort(objectives: np.ndarray) -> list[list[int]]:
    n = len(objectives)
    dominates: list[list[int]] = [[] for _ in range(n)]
    domination_count = np.zeros(n, dtype=int)
    fronts: list[list[int]] = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if _dominates(objectives[p], objectives[q]):
                dominates[p].append(q)
            elif _dominates(objectives[q], objectives[p]):
                domination_count[p] += 1
        if domination_count[p] == 0:
            fronts[0].append(p)

    level = 0
    while level < len(fronts) and fronts[level]:
        next_front: list[int] = []
        for p in fronts[level]:
            for q in dominates[p]:
                domination_count[q] -= 1
                if domination_count[q] == 0:
                    next_front.append(q)
        if next_front:
            fronts.append(next_front)
        level += 1
    return fronts


def _crowding_distance(objectives: np.ndarray, front: list[int]) -> dict[int, float]:
    if not front:
        return {}
    distance = {index: 0.0 for index in front}
    if len(front) <= 2:
        return {index: float('inf') for index in front}
    front_values = objectives[front]
    for objective_index in range(objectives.shape[1]):
        order = np.argsort(front_values[:, objective_index], kind='stable')
        ordered_indices = [front[position] for position in order]
        distance[ordered_indices[0]] = float('inf')
        distance[ordered_indices[-1]] = float('inf')
        lo = float(front_values[order[0], objective_index])
        hi = float(front_values[order[-1], objective_index])
        if hi <= lo:
            continue
        for position in range(1, len(order) - 1):
            current = ordered_indices[position]
            if np.isinf(distance[current]):
                continue
            previous_value = float(front_values[order[position - 1], objective_index])
            next_value = float(front_values[order[position + 1], objective_index])
            distance[current] += (next_value - previous_value) / (hi - lo)
    return distance


def _ranks_and_crowding(objectives: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
    fronts = _non_dominated_sort(objectives)
    ranks = np.full(len(objectives), fill_value=len(fronts) + 1, dtype=int)
    crowding = np.zeros(len(objectives), dtype=float)
    for rank, front in enumerate(fronts):
        for index in front:
            ranks[index] = rank
        distances = _crowding_distance(objectives, front)
        for index, value in distances.items():
            crowding[index] = value
    return ranks, crowding, fronts


def _tournament(rng: np.random.Generator, ranks: np.ndarray, crowding: np.ndarray) -> int:
    left, right = rng.integers(0, len(ranks), size=2)
    if ranks[left] < ranks[right]:
        return int(left)
    if ranks[right] < ranks[left]:
        return int(right)
    if crowding[left] > crowding[right]:
        return int(left)
    if crowding[right] > crowding[left]:
        return int(right)
    return int(left if rng.random() < 0.5 else right)


def _make_offspring(
    population: np.ndarray,
    objectives: np.ndarray,
    rng: np.random.Generator,
    lower: np.ndarray,
    upper: np.ndarray,
) -> np.ndarray:
    ranks, crowding, _ = _ranks_and_crowding(objectives)
    children: list[np.ndarray] = []
    span = upper - lower
    while len(children) < len(population):
        parent_a = population[_tournament(rng, ranks, crowding)]
        parent_b = population[_tournament(rng, ranks, crowding)]
        blend = rng.random(len(lower))
        child_a = blend * parent_a + (1.0 - blend) * parent_b
        child_b = blend * parent_b + (1.0 - blend) * parent_a
        for child in (child_a, child_b):
            mutation_mask = rng.random(len(lower)) < (1.0 / len(lower))
            gaussian = rng.normal(0.0, 0.08, size=len(lower)) * span
            child = child + mutation_mask * gaussian
            if rng.random() < 0.08:
                dimension = int(rng.integers(0, len(lower)))
                child[dimension] = rng.uniform(lower[dimension], upper[dimension])
            child = np.clip(child, lower, upper)
            children.append(child)
            if len(children) >= len(population):
                break
    return np.asarray(children, dtype=np.float64)


def _environmental_selection(
    population: np.ndarray,
    objectives: np.ndarray,
    target_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    _, _, fronts = _ranks_and_crowding(objectives)
    selected: list[int] = []
    for front in fronts:
        if len(selected) + len(front) <= target_size:
            selected.extend(front)
            continue
        distances = _crowding_distance(objectives, front)
        ordered = sorted(front, key=lambda index: distances[index], reverse=True)
        selected.extend(ordered[: target_size - len(selected)])
        break
    indices = np.asarray(selected, dtype=int)
    return population[indices], objectives[indices]


def _run_nsga2(
    validation_df: pd.DataFrame,
    seed: int,
    population_size: int,
    generations: int,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    rng = np.random.default_rng(seed)
    lower = np.asarray([0.02, 0.08, 1.0, 0.0], dtype=np.float64)
    upper = np.asarray([0.90, 0.99, 20.0, 30.0], dtype=np.float64)
    population = rng.uniform(lower, upper, size=(population_size, len(lower)))
    objectives = _evaluate_population(population, validation_df)
    history: list[dict] = []

    for generation in range(1, generations + 1):
        offspring = _make_offspring(population, objectives, rng, lower, upper)
        offspring_objectives = _evaluate_population(offspring, validation_df)
        combined_population = np.vstack([population, offspring])
        combined_objectives = np.vstack([objectives, offspring_objectives])
        population, objectives = _environmental_selection(
            combined_population, combined_objectives, population_size
        )
        _, _, fronts = _ranks_and_crowding(objectives)
        front = fronts[0] if fronts else []
        history.append({
            'seed': seed,
            'generation': generation,
            'pareto_size': len(front),
            'best_false_safe': float(objectives[:, 0].min()),
            'best_selective_error': float(objectives[:, 1].min()),
            'best_intervention_rate': float(objectives[:, 2].min()),
            'best_compute_cost': float(objectives[:, 3].min()),
        })
        print(
            f'[NSGA-II] seed={seed} generation={generation:02d}/{generations} '
            f'pareto={len(front)} fsr={objectives[:, 0].min():.4f} '
            f'error={objectives[:, 1].min():.4f}'
        )

    _, _, fronts = _ranks_and_crowding(objectives)
    pareto_indices = fronts[0] if fronts else list(range(len(population)))
    return population[pareto_indices], objectives[pareto_indices], history


def optimize_policy(
    validation_df: pd.DataFrame,
    output_dir: str | Path,
    seeds: tuple[int, ...] = (42, 43, 44),
    population: int = 48,
    generations: int = 35,
) -> tuple[pd.DataFrame, dict, dict]:
    """Approximate Pareto-optimal intervention policies with NSGA-II.

    This implementation is self-contained and does not require pymoo, which
    makes the one-day pipeline less fragile on existing SplaTAM environments.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if validation_df.empty:
        raise RuntimeError('Validation data are required for policy optimization.')

    all_rows: list[dict] = []
    all_history: list[dict] = []
    for seed in seeds:
        x_values, f_values, history = _run_nsga2(
            validation_df,
            seed=seed,
            population_size=population,
            generations=generations,
        )
        all_history.extend(history)
        for x, f in zip(x_values, f_values):
            tau_refine = float(np.clip(x[0], 0.02, 0.90))
            tau_freeze = float(np.clip(max(tau_refine + 0.03, x[1]), 0.08, 0.999))
            all_rows.append({
                'seed': seed,
                'tau_refine': tau_refine,
                'tau_freeze': tau_freeze,
                'freeze_len': int(np.clip(round(x[2]), 1, 20)),
                'n_extra': int(np.clip(round(x[3]), 0, 30)),
                'false_safe_rate': float(f[0]),
                'selective_error': float(f[1]),
                'intervention_rate': float(f[2]),
                'compute_cost': float(f[3]),
            })

    candidates = pd.DataFrame(all_rows).drop_duplicates(
        subset=['tau_refine', 'tau_freeze', 'freeze_len', 'n_extra'], keep='first'
    )
    if candidates.empty:
        raise RuntimeError('NSGA-II returned no policies.')

    candidate_objectives = candidates[
        ['false_safe_rate', 'selective_error', 'intervention_rate', 'compute_cost']
    ].to_numpy(dtype=float)
    fronts = _non_dominated_sort(candidate_objectives)
    pareto = candidates.iloc[fronts[0]].copy().reset_index(drop=True)

    objective_cols = ['false_safe_rate', 'selective_error', 'intervention_rate', 'compute_cost']
    normalized = pareto[objective_cols].copy()
    for column in objective_cols:
        lo = float(normalized[column].min())
        hi = float(normalized[column].max())
        normalized[column] = 0.0 if hi <= lo else (normalized[column] - lo) / (hi - lo)
    pareto['knee_distance'] = np.sqrt(np.square(normalized.to_numpy(dtype=float)).sum(axis=1))
    knee_row = pareto.sort_values(['knee_distance', 'false_safe_rate']).iloc[0]
    knee_policy = {
        'type': 'nsga2_knee',
        'tau_refine': float(knee_row['tau_refine']),
        'tau_freeze': float(knee_row['tau_freeze']),
        'freeze_len': int(knee_row['freeze_len']),
        'n_extra': int(knee_row['n_extra']),
        'rollback_pose': True,
        'validation_objectives': {column: float(knee_row[column]) for column in objective_cols},
    }

    fixed_candidates = []
    for threshold in np.linspace(0.02, 0.98, 193):
        sim = simulate_policy(validation_df, threshold, threshold, freeze_len=1, n_extra=0)
        fixed_candidates.append({
            'threshold': float(threshold),
            'false_safe_rate': sim.false_safe_rate,
            'selective_error': sim.selective_error,
            'intervention_rate': sim.intervention_rate,
            'compute_cost': sim.compute_cost,
        })
    fixed_df = pd.DataFrame(fixed_candidates)
    feasible = fixed_df[fixed_df['intervention_rate'] <= 0.25]
    if feasible.empty:
        fixed_row = fixed_df.sort_values(['false_safe_rate', 'intervention_rate']).iloc[0]
    else:
        fixed_row = feasible.sort_values(
            ['false_safe_rate', 'selective_error', 'intervention_rate']
        ).iloc[0]
    fixed_policy = {
        'type': 'fixed_threshold',
        'tau_refine': float(fixed_row['threshold']),
        'tau_freeze': float(fixed_row['threshold']),
        'freeze_len': 1,
        'n_extra': 0,
        'rollback_pose': True,
        'validation_objectives': {
            'false_safe_rate': float(fixed_row['false_safe_rate']),
            'selective_error': float(fixed_row['selective_error']),
            'intervention_rate': float(fixed_row['intervention_rate']),
            'compute_cost': float(fixed_row['compute_cost']),
        },
    }

    candidates.to_csv(output_dir / 'nsga2_all_candidates.csv', index=False)
    pareto.to_csv(output_dir / 'pareto_front.csv', index=False)
    pd.DataFrame(all_history).to_csv(output_dir / 'nsga2_history.csv', index=False)
    fixed_df.to_csv(output_dir / 'fixed_threshold_search.csv', index=False)
    (output_dir / 'nsga2_knee.json').write_text(json.dumps(knee_policy, indent=2), encoding='utf-8')
    (output_dir / 'fixed_threshold.json').write_text(json.dumps(fixed_policy, indent=2), encoding='utf-8')
    return pareto, knee_policy, fixed_policy
