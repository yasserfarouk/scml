import itertools
import random
import sys
import time
import traceback
from collections import namedtuple
from collections.abc import Iterable
from multiprocessing import cpu_count
from pathlib import Path
from typing import Any

import click
import pandas as pd
from joblib import Parallel, delayed
from negmas.helpers import unique_name
from rich.progress import track

from scml import DecentralizingAgent, SCML2020World

try:
    from negmas.helpers.rand import seed_all, task_seed
except ImportError:  # negmas is too old to have a global seed
    seed_all = task_seed = None  # type: ignore[assignment]

N_STEPS = 10
N_WORLDS = 2
COMPACT = True
NOLOGS = True

Constraint = namedtuple(
    "Constraint",
    ["condition_vars", "condition_values", "conditioned_var", "feasible_values"],
)


def bankruptcy_level(world: SCML2020World):
    return world.bankruptcy_rate


def relative_productivity(world: SCML2020World):
    return world.relative_productivity


def n_bankrupt(world: SCML2020World):
    return world.num_bankrupt


def relative_welfare_all(world: SCML2020World):
    return world.relative_welfare(include_bankrupt=True)


def relative_welfare_non_bankrupt(world: SCML2020World):
    return world.relative_welfare(include_bankrupt=False)


def welfare_all(world: SCML2020World):
    return world.welfare(include_bankrupt=True)


def welfare_non_bankrupt(world: SCML2020World):
    return world.welfare(include_bankrupt=False)


def productivity(world: SCML2020World):
    return world.relative_productivity


def bankruptcy_rate(world: SCML2020World):
    return world.bankruptcy_rate


def contract_execution(world: SCML2020World):
    return world.contract_execution_fraction


def breach_rate(world: SCML2020World):
    return world.breach_rate


dep_vars = {
    "relative_welfare_all": relative_welfare_all,
    "relative_welfare_non_bankrupt": relative_welfare_non_bankrupt,
    "welfare_all": welfare_all,
    "welfare_non_bankrupt": welfare_non_bankrupt,
    "productivity": productivity,
    "relative_productivity": relative_productivity,
    "bankruptcy_rate": bankruptcy_rate,
    "contract_execution": contract_execution,
    "breach_rate": breach_rate,
}

fixed_vars = {
    "initial_balance": None,
    "cost_increases_with_level": True,
    "bankruptcy_limit": 1.0,
    "n_steps": N_STEPS,
    "neg_n_steps": 20,
    "negotiation_speed": None,
    "cash_availability": (0.8, 1.0),
    "max_productivity": (0.8, 1.0),
    "compact": COMPACT,
    "no_logs": NOLOGS,
    "agent_types": [DecentralizingAgent],
}


def jobs(n_jobs: float | int) -> int:
    """Number of parallel jobs: all cores for zero/negative values, a fraction of the cores for a float in (0, 1), else `n_jobs`."""
    if n_jobs <= 0:
        return cpu_count()
    if isinstance(n_jobs, float) and n_jobs < 1:
        return max(1, int(0.5 + n_jobs * cpu_count()))
    return int(n_jobs)


def get_var_vals(var: str, val: Any) -> dict[str, Any]:
    """Extracts variable name and value allowing for multiple names separated by semicolon"""
    if ";" not in var:
        return {var: val}
    return dict(zip(var.split(";"), val, strict=False))


def _scml_base_world_metrics(world) -> dict[str, Any]:
    from scml.placement import all_factories_metrics

    return all_factories_metrics(world)


def _world_type(world_config: dict[str, Any]):
    from negmas.helpers import get_class

    world_type = world_config.get("world_type")
    return SCML2020World if world_type is None else get_class(world_type)


def run_config(world_config: dict[str, Any], funcs: list[str]):
    """Runs a single configuration and returns values of all functions for that configuration

    Args:
        world_config: Parameters passed to the world generator. The optional key `world_type` (a class or its full name,
                      default `SCML2020World`) selects the world class, so OneShot and Std worlds (e.g.
                      `SCML2024OneShotWorld`, `SCML2027StdWorld`) can be used and even compared in one experiment.
        funcs: Names of dependent variables in `dep_vars` (used for `SCML2020World` worlds only). For OneShot/Std
               worlds the metrics of `scml.placement.all_factories_metrics` are returned instead.

    Remarks:
        - Keys starting with an underscore (e.g. `_placement`) are labels: they are not passed to the generator but are
          copied to the results (useful to name conditions such as placements).
    """
    from scml.oneshot.world import SCMLBaseWorld

    world_config = dict(world_config)
    world_type = _world_type(world_config)
    world_config.pop("world_type", None)
    labels = {k: world_config.pop(k) for k in list(world_config.keys()) if k.startswith("_")}
    world = world_type(**world_type.generate(**world_config))
    is_base = isinstance(world, SCMLBaseWorld)
    results = dict(labels)
    results["log_folder"] = world.log_folder
    try:
        _start = time.perf_counter()
        world.run()
        _end = time.perf_counter()
        if is_base:
            results.update(_scml_base_world_metrics(world))
        else:
            results.update({func: dep_vars[func](world) for func in funcs})
        results["time"] = _end - _start
        results["time_per_step"] = (_end - _start) / world.n_steps
        results["failed_run"] = False
        results["exception"] = None
    except Exception as e:
        _, _, exc_traceback = sys.exc_info()
        print(f"Exception occurred: {str(e)}\n{traceback.format_tb(exc_traceback)}")
        if not is_base:
            results.update({func: float("nan") for func in funcs})
        results["time"] = float("nan")
        results["time_per_step"] = float("nan")
        results["failed_run"] = True
        results["exception"] = str(e)

    results.update({k: v for k, v in world_config.items() if k not in results})
    if world_type is not SCML2020World:
        results["world_type"] = world_type.__name__
    results.update({k: v for k, v in world.info.items() if k not in results})
    return results


def satisfied(config: dict[str, Any], constraints: Iterable[Constraint]) -> bool:
    """
    Tests whether the constraints are all satisfied in the config or not

    Args:
        config:
        constraints:

    Returns:

    """
    for c in constraints:
        if not all(config[var] in val for var, val in zip(c.condition_vars, c.condition_values, strict=False)):
            continue
        if config[c.conditioned_var] not in c.feasible_values:
            return False
    return True


def generate_configs_factorial(
    ind_vars: dict[str, list],
    fixed_vars: dict[str, Any],
    n_worlds_per_condition=5,
    constraints: tuple[Constraint, ...] = (),
) -> list[dict[str, Any]]:
    """
    Generates all configs for an experiment with a factorial design

    Args:
        ind_vars: Independent variables and their list of values
        fixed_vars: Fixed variables to be passed directly to the world generator
        n_worlds_per_condition: Number of simulations for each config
        constraints: list of constraints that must be satisfied by all configs tested

    Returns:
        list of configs

    """
    combinations = []
    for vlist in ind_vars.values():
        combinations.append([])
        for v in vlist:
            combinations[-1].append(v)
    combinations = itertools.product(*combinations)
    configs = []
    for c in combinations:
        d = {}
        for key, value in zip(ind_vars.keys(), c, strict=False):
            d.update(get_var_vals(key, value))
        config = dict(**fixed_vars)
        config.update(d)
        if not satisfied(config, constraints):
            continue
        configs += [config] * n_worlds_per_condition
    return configs


def generate_configs_single(
    ind_var: str,
    ind_values: list[Any],
    fixed_vars: dict[str, Any],
    n_worlds_per_condition=5,
) -> list[dict[str, Any]]:
    """
    Generates all configs for an experiment with a factorial design

    Args:
        ind_var: The independent variable. Note that multiple variables can be passed by separating them with
                 semicolons
        ind_values: The values to try for that independent variable. Note that multiple values can be passed in a
                    tuple
        fixed_vars: Fixed variables to be passed directly to the world generator
        n_worlds_per_condition: Number of simulations for each config

    Returns:
        list of configs

    """
    configs = []
    for val in ind_values:
        vars_ = dict(**fixed_vars)
        vars_.update(get_var_vals(ind_var, val))
        configs += [vars_] * n_worlds_per_condition
    return configs


def _task_seeds(n: int) -> list[int | None]:
    """A distinct reproducible seed per config, or `None`s when unseeded.

    Parallel workers are separate processes that each re-apply
    ``NEGMAS_RAND_SEED`` as they import negmas, so without this every worker
    starts from the same stream and the repetitions of one configuration
    collapse onto a single outcome. All seeds are derived up-front from the
    run's base seed so a serial run reproduces a parallel one.
    """
    if task_seed is None:
        return [None] * n
    return [task_seed(i) for i in range(n)]


def run_config_seeded(seed: int | None, world_config: dict[str, Any], funcs: list[str]):
    """Runs `run_config` after seeding this process with ``seed`` (if any)."""
    if seed is not None and seed_all is not None:
        seed_all(seed)
    return run_config(world_config, funcs)


def run_configs(configs: Iterable[dict[str, Any]], n_jobs: int) -> pd.DataFrame:
    """Runs every config (see `run_config`) serially (`n_jobs == 1`) or in parallel and returns one row per config."""
    configs = list(configs)
    seeds = _task_seeds(len(configs))
    if n_jobs == 1:
        results = []
        for seed, world_config in zip(seeds, configs, strict=True):
            results.append(run_config_seeded(seed, world_config, list(dep_vars.keys())))
        return pd.DataFrame(results)

    results = Parallel(n_jobs=n_jobs)(
        delayed(run_config_seeded)(seeds[i], configs[i], list(dep_vars.keys())) for i in track(range(len(configs)))
    )
    return pd.DataFrame(results)


def run(
    ind_vars: dict[str, list],
    fixed_vars: dict[str, Any],
    n_worlds_per_condition=5,
    factorial: bool = True,
    constraints: tuple[Constraint, ...] = (),
    n_jobs: float | int = 0,
) -> pd.DataFrame:
    """
    Runs an experiment
    Args:
        ind_vars: The independent variables
        fixed_vars: Variables not tested but passed to the world generator
        n_worlds_per_condition: Number of simulations to run for each condition
        factorial: If true run all possibilities, otherwise test each ind_var in an experiment (much faster)
        constraints: list of constraints for world generation each specifying the feasible values of an independent
                     variable given that a condition is met
        n_jobs: Number of jobs to use. If 1, processing will be serial. If zero all processes will be used. If a
                a fraction between zero and one, this fraction of CPU count will be used
    Returns:
        A dataframe with the results
    """
    n_jobs = jobs(n_jobs)
    if factorial:
        configs = generate_configs_factorial(ind_vars, fixed_vars, n_worlds_per_condition, constraints)
    else:
        configs = []
        for k, v in ind_vars.items():
            configs += generate_configs_single(k, v, fixed_vars, n_worlds_per_condition)
    print(f"Will run a total of {len(configs)} configs using {n_jobs} core{'s' if n_jobs > 1 else ''}")
    return run_configs(configs, n_jobs)


@click.command("Runs an experiment")
@click.option(
    "-w",
    "--worlds",
    type=int,
    default=N_WORLDS,
    help="Number of world simulation per condition",
)
@click.option(
    "-s",
    "--steps",
    type=int,
    default=N_STEPS,
    help="Number of simulation steps per world",
)
@click.option(
    "--factorial/--independent",
    default=False,
    help="Factorial experiments will try all combinations of "
    "all independent variables. Independent experiments"
    " will run a set of simulations for each independent variable"
    " independently. Factorial experiments will need exponentially "
    "more simulations",
)
@click.option(
    "-v",
    "--variables",
    type=str,
    default="all",
    help="A semicolon separated list of independent variable names to try. The special value 'all' will use all independent variables",
)
@click.option(
    "--compact/--debug",
    default=COMPACT,
    help="Compact fast run or slower run with more extensive logs for debugging",
)
@click.option(
    "--log/--nolog",
    default=not NOLOGS,
    help="Whether to keep or not keep logs. Should not use --nolog except with --compact.",
)
@click.option("-n", "--name", type=str, default=None, help="Experiment Name")
@click.option(
    "-j",
    "--jobs",
    type=int,
    default=0,
    help="Number of parallel jobs to use. 0 means use all cores.",
)
def main(worlds, factorial, variables, name, steps, compact, log, jobs):
    fixed_vars["n_steps"] = steps
    fixed_vars["compact"] = compact
    fixed_vars["no_logs"] = not log
    ind_vars = {
        "borrow_on_breach": [True, False],
        "buy_missing_products": [True, False],
        "production_buy_missing": [True, False],
        "exogenous_buy_missing": [True, False],
        "production_no_borrow": [True, False],
        "exogenous_no_borrow": [True, False],
        "exogenous_force_max": [True, False],
        "breach_penalty;production_penalty;exogenous_penalty": [
            (0.15, 0.15, 0.15),
            (0.25, 0.25, 0.25),
        ],
        "interest_rate": [0.04, 0.08],
        "signing_delay": [0, 1],
    }

    all_vars = dict(ind_vars)
    if variables is not None and variables != "all":
        variables = variables.split(";")
        ind_vars = {k: v for k, v in ind_vars.items() if k in variables}

    untested = list(set(all_vars.keys()) - set(ind_vars.keys()))
    for v in untested:
        if ";" in v:
            vs = v.split(";")
            vals = random.sample(all_vars[v], 1)[0]
            fixed_vars.update(dict(zip(vs, vals, strict=False)))
            continue
        fixed_vars[v] = random.sample(all_vars[v], 1)[0]

    constraints = (
        Constraint(
            condition_vars=["borrow_on_breach"],
            condition_values=[[False]],
            conditioned_var="production_no_borrow",
            feasible_values=[True],
        ),
        Constraint(
            condition_vars=["borrow_on_breach"],
            condition_values=[[False]],
            conditioned_var="exogenous_no_borrow",
            feasible_values=[True],
        ),
        Constraint(
            condition_vars=["exogenous_force_max"],
            condition_values=[[False]],
            conditioned_var="production_no_borrow",
            feasible_values=[False],
        ),
        Constraint(
            condition_vars=["exogenous_force_max"],
            condition_values=[[True]],
            conditioned_var="exogenous_buy_missing",
            feasible_values=[True],
        ),
    )
    print(
        f"Running experiment:\n"
        f"Independent Variables {list(ind_vars.keys())}\nDependent Variables: {list(dep_vars.keys())}\n"
        f"Untested Variables: {list(fixed_vars.keys())}\n"
        f"n. runs per world: {worlds} ({'factorial' if factorial else 'non-factorial'})"
    )
    path = Path.home() / "negmas" / "experiments" / unique_name("E" if name is None else name, add_time=True, sep="")
    path.mkdir(parents=True, exist_ok=True)
    run(ind_vars, fixed_vars, worlds, factorial, constraints, n_jobs=jobs).to_csv(path / "results.csv")
