#!/usr/bin/env python
"""The SCML universal command line tool"""

import contextlib
import inspect
import math
import os
import sys
import traceback
from collections import defaultdict
from functools import partial
from pathlib import Path
from pprint import pformat, pprint
from time import perf_counter

import click
import click_config_file
import negmas
import numpy as np
import pandas as pd
import yaml
from click_aliases import ClickAliasedGroup
from negmas import save_stats
from negmas.helpers import get_full_type_name, humanize_time, unique_name
from negmas.helpers.inout import load
from negmas.tournaments import TournamentResults
from rich import print
from rich.progress import track
from tabulate import tabulate

import scml

# from scml.oneshot import SCML2020OneShotWorld, SCML2023OneShotWorld, SCML2024OneShotWorld
from scml.oneshot.world import (
    SCML2021OneShotWorld,
    SCML2022OneShotWorld,
    SCML2023OneShotWorld,
    SCML2024OneShotWorld,
    SCML2025OneShotWorld,
    SCML2026OneShotWorld,
    SCML2027OneShotWorld,
)
from scml.scml2019 import FactoryManager, SCML2019World
from scml.scml2019.utils19 import (
    DefaultGreedyManager,
    anac2019_collusion,
    anac2019_sabotage,
    anac2019_std,
)
from scml.scml2020.agent import SCML2020Agent
from scml.scml2020.common import is_system_agent
from scml.scml2020.world import (
    SCML2020World,
    SCML2021World,
    SCML2022World,
    SCML2023World,
)
from scml.std.world import SCML2024StdWorld, SCML2025StdWorld, SCML2026StdWorld, SCML2027StdWorld
from scml.utils import (
    DefaultAgents,
    DefaultAgents2022,
    DefaultAgentsOneShot2022,
    anac2020_collusion,
    anac2020_std,
    anac2021_collusion,
    anac2021_oneshot,
    anac2021_std,
    anac2022_collusion,
    anac2022_oneshot,
    anac2022_std,
    anac2023_collusion,
    anac2023_oneshot,
    anac2023_std,
    anac2024_oneshot,
    anac2024_std,
    anac2025_oneshot,
    anac2025_std,
    anac2026_oneshot,
    anac2026_std,
    anac2027_oneshot,
    anac2027_std,
    default_non_competitors,
)

try:
    from scml.vendor.quick.quick import gui_option  # type: ignore
except Exception:

    def gui_option(x):
        return x


with contextlib.suppress(Exception):
    # disable a warning in yaml 1b1 version
    yaml.warnings({"YAMLLoadWarning": False})

n_completed = 0
n_total = 0

DEFAULT_STD_OLD = "RandomAgent;BuyCheapSellExpensiveAgent;SatisficerAgent;DecentralizingAgent;DoNothingAgent"
DEFAULT_STD_2021 = "MarketAwareDecentralizingAgent;RandomAgent;SatisficerAgent;DecentralizingAgent"
DEFAULT_ONESHOT = "GreedySyncAgent;SyncRandomOneShotAgent"
DEFAULT_STD = "GreedySyncAgent;SyncRandomStdAgent;SyncRandomOneShotAgent"

DEFAULT_2021_NONCOMPETITORS = [
    "scml.scml2020.agents.DecentralizingAgent",
    "scml.scml2020.agents.BuyCheapSellExpensiveAgent",
]


def _contract_partners(contract: dict) -> tuple[str, ...]:
    """Returns the partner ids of a saved contract.

    Remarks:
        - Oneshot/std worlds save a ``partners`` entry; SCML2020-style worlds only save ``seller`` and ``buyer``.
    """
    if "partners" in contract:
        return tuple(contract["partners"])
    return (contract["seller"], contract["buyer"])


DEFAULT_STD_NONCOMPETITORS_OLD = [
    "scml.scml2020.agents.DecentralizingAgent",
    "scml.scml2020.agents.BuyCheapSellExpensiveAgent",
]
DEFAULT_ONESHOT_NONCOMPETITORS = [
    "scml.oneshot.agents.RandDistOneShotAgent",
    "scml.oneshot.agents.EqualDistOneShotAgent",
]

DEFAULT_STD_NONCOMPETITORS = [
    "scml.std.agents.GreedyStdAgent",
    "scml.std.agents.RandomStdAgent",
    "scml.std.agents.SyncRandomStdAgent",
]


def _reveal_names_by_default(year: int) -> bool:
    """Whether agent names show agent types when --reveal-names/--hide-names is not given.

    Official competitions hide types from 2027 on; earlier years keep showing them.
    """
    return year < 2027


def _default_noncompetitor_names(year: int, oneshot: bool) -> str:
    """The year's default background agents for a tournament command, as the ';'-separated --non-competitors value.

    These are the agents the year's tournaments actually use (see `scml.utils.default_non_competitors`).
    """
    return ";".join(get_full_type_name(_) for _ in default_non_competitors(year, oneshot))


def get_range(x, x_min, x_max):
    """Gets a range with possibly overriding it with a single value"""
    if x is not None:
        return x, x
    return x_min, x_max


def default_log_path():
    """Default location for all logs"""
    return Path.home() / "negmas" / "logs"


DB_FOLDER = default_log_path().parent / "runsdb"
DB_NAME = "rundb.csv"


def save_run_info(name: str, log_path: Path | str | None, type_: str = "world", path: Path = DB_FOLDER):
    if log_path is None:
        return
    log_path = Path(log_path)
    try:
        path.mkdir(parents=True, exist_ok=True)
        with open(path / DB_NAME, "a", encoding="utf-8") as f:
            f.write(f"{name},{type_},{str(log_path)}\n")
    except Exception as e:
        print(f"Failed to save run info: {str(e)}")


def default_tournament_path():
    """The default path to store tournament run info"""
    return default_log_path() / "tournaments"


def default_world_path():
    """The default path to store world run info"""
    return default_log_path() / "scml"


def print_progress(_, i, n) -> None:
    """Prints the progress of a tournament"""
    global n_completed, n_total
    n_completed = i + 1
    n_total = n
    print(
        f"{n_completed:04} of {n:04} worlds completed ({n_completed / n:0.2%})",
        flush=True,
    )


def print_world_progress(world) -> None:
    """Prints the progress of a world"""
    step = world.current_step + 1
    s = f"SCML2020World# {n_completed:04}: {step:04}  of {world.n_steps:04} steps completed ({step / world.n_steps:0.2f}) "
    if n_total > 0:
        s += f"TOTAL: ({n_completed + step / world.n_steps / n_total:0.2f})"
    print(s, flush=True)


def shortest_unique_names(strs: list[str], sep="."):
    """
    Finds the shortest unique strings starting from the end of each input
    string based on the separator.

    The final strings will only be unique if the inputs are unique.

    Example:
        given ["a.b.c", "d.e.f", "a.d.c"] it will generate ["b.c", "f", "d.c"]
    """
    lsts = [_.split(sep) for _ in strs]
    names = [_[-1] for _ in lsts]
    if len(names) == len(set(names)):
        return names
    locs = defaultdict(list)
    for i, s in enumerate(names):
        locs[s].append(i)
    mapping = {"": ""}
    for s, loc_ in locs.items():
        if len(s) < 1:
            continue
        if len(loc_) == 1:
            mapping[strs[loc_[0]]] = s
            continue
        strs_new = [sep.join(lsts[_][:-1]) for _ in loc_]
        prefixes = shortest_unique_names(strs_new, sep)
        for loc, prefix in zip(loc_, prefixes, strict=False):
            x = sep.join([prefix, s])
            if x.startswith(sep):
                x = x[len(sep) :]
            mapping[strs[loc]] = x
    return [mapping[_] for _ in strs]


def nCr(n, r):
    return math.factorial(n) / math.factorial(r) / math.factorial(n - r)


click.option = partial(click.option, show_default=True)


@gui_option
@click.group(cls=ClickAliasedGroup)
def main():
    pass


def display_results(results, metric, file_name=None):
    with open(file_name, "w", encoding="utf-8") if file_name else contextlib.nullcontext() as file:

        def print_and_save(x):
            print(x)
            if file:
                file.write(x)

        viewmetric = ["50%" if metric == "median" and "median" not in results.score_stats.columns else metric]
        if results is None or results.score_stats is None or len(results.score_stats) == 0:
            print("[red]No results found[/red]")
            return
        strs = results.score_stats["agent_type"].values.tolist()
        short_names = shortest_unique_names(strs)
        mapping = dict(zip(strs, short_names, strict=False))
        results.score_stats["agent_type"] = short_names
        try:
            xdata = results.score_stats.sort_values(by=viewmetric, ascending=False)
        except Exception:
            xdata = results.score_stats
        print_and_save(tabulate(xdata, headers="keys", tablefmt="psql"))
        if metric in ("mean", "sum"):
            results.ttest["a"] = [mapping[_] for _ in results.ttest["a"]]
            results.ttest["b"] = [mapping[_] for _ in results.ttest["b"]]
            print_and_save(tabulate(results.ttest, headers="keys", tablefmt="psql"))
        else:
            results.kstest["a"] = [mapping[_] for _ in results.kstest["a"]]
            results.kstest["b"] = [mapping[_] for _ in results.kstest["b"]]
            print_and_save(tabulate(results.kstest, headers="keys", tablefmt="psql"))

        if results.agg_stats is not None and len(results.agg_stats) > 0:
            agg_stats = results.agg_stats.loc[
                :,
                [
                    "n_negotiations_sum",
                    "n_contracts_concluded_sum",
                    "n_contracts_signed_sum",
                    "n_contracts_executed_sum",
                    "activity_level_sum",
                ],
            ]
            agg_stats.columns = [
                "negotiated",
                "concluded",
                "signed",
                "executed",
                "business",
            ]
            print_and_save(tabulate(agg_stats.describe(), headers="keys", tablefmt="psql"))


def _path(path) -> Path:
    """Creates an absolute path from given path which can be a string"""
    if isinstance(path, Path):
        return path.absolute()
    path.replace("/", os.sep)
    if isinstance(path, str) and path.startswith("~"):
        path = Path.home() / (os.sep.join(path.split(os.sep)[1:]))
    return Path(path).absolute()


@main.command(help="Run an SCML2019 world simulation")  # type: ignore
@click.option("--steps", default=100, type=int, help="Number of steps.")
@click.option(
    "--levels",
    default=3,
    type=int,
    help="Number of intermediate production levels (processes). -1 means a single product and no factories.",
)
@click.option(
    "--competitors",
    default="GreedyFactoryManager",
    help="A semicolon (;) separated list of agent types to use for the competition.",
)
@click.option(
    "--log",
    type=click.Path(file_okay=False, dir_okay=True),
    default=default_log_path(),
    help="Default location to save logs (A folder will be created under it)",
)
@click.option(
    "--log-ufuns/--no-ufun-logs",
    default=False,
    help="Log ufuns into their own CSV file. Only effective if --debug is given",
)
@click.option(
    "--log-negs/--no-neg-logs",
    default=True,
    help="Log all negotiations. Only effective if --debug is given",
)
@click.option(
    "--compact/--debug",
    default=False,
    help="If True, effort is exerted to reduce the memory footprint whichincludes reducing logs dramatically.",
)
@click.option(
    "--raise-exceptions/--ignore-exceptions",
    default=True,
    help="Whether to ignore agent exceptions",
)
@click.option(
    "--path",
    default="",
    help="A path to be added to PYTHONPATH in which all competitors are stored. You can path a : separated list of "
    "paths on linux/mac and a ; separated list in windows",
)
@click.option(
    "--world-config",
    type=click.Path(dir_okay=False, file_okay=True),
    default=None,
    multiple=False,
    help="A file to load extra configuration parameters for world simulations from.",
)
@click_config_file.configuration_option()
def run2019(
    steps,
    levels,
    competitors,
    log,
    compact,
    log_ufuns,
    log_negs,
    raise_exceptions,
    path,
    world_config,
):
    kwargs = {
        "no_bank": True,
        "no_insurance": False,
        "prevent_cfp_tampering": True,
        "ignore_negotiated_penalties": False,
        "neg_step_time_limit": 10,
        "breach_penalty_society": 0.02,
        "premium": 0.03,
        "premium_time_increment": 0.1,
        "premium_breach_increment": 0.001,
        "max_allowed_breach_level": None,
        "breach_penalty_society_min": 0.0,
        "breach_penalty_victim": 0.0,
        "breach_move_max_product": True,
        "transfer_delay": 0,
        "start_negotiations_immediately": False,
        "catalog_profit": 0.15,
        "financial_reports_period": 10,
        "default_price_for_products_without_one": 1,
        "compensation_fraction": 0.5,
    }
    if world_config is not None and len(world_config) > 0:
        for wc in world_config:
            kwargs.update(load(wc))
    if len(path) > 0:
        sys.path.append(path)

    params = {"steps": steps, "levels": levels}
    if compact:
        log_ufuns = False
        log_negs = False
    log_dir = _path(log)
    world_name = unique_name(base="scml", add_time=True, rand_digits=0)
    log_dir = log_dir / world_name
    log_dir = log_dir.absolute()
    os.makedirs(log_dir, exist_ok=True)

    factory_kwargs = {}
    exception = None

    def _no_default(s):
        return not (s.startswith("scml.scml2019") and s.endswith("GreedyFactoryManager"))

    all_competitors = competitors.split(";")
    for i, cp in enumerate(all_competitors):
        if "." not in cp:
            all_competitors[i] = "scml.scml2019.factory_managers." + cp
    all_competitors_params = [{} if _no_default(_) else factory_kwargs for _ in all_competitors]

    world = SCML2019World.chain_world(
        n_steps=steps,
        n_intermediate_levels=levels,
        default_manager_params=factory_kwargs,
        compact=compact,
        agent_names_reveal_type=True,
        log_ufuns=log_ufuns,
        manager_types=all_competitors,
        manager_params=all_competitors_params,
        log_negotiations=log_negs,
        log_folder=log_dir,
        name=world_name,
        ignore_agent_exceptions=not raise_exceptions,
        ignore_contract_execution_exceptions=not raise_exceptions,
        ignore_simulation_exceptions=not raise_exceptions,
        ignore_negotiation_exceptions=not raise_exceptions,
        **kwargs,  # type: ignore
    )
    failed = False
    strt = perf_counter()
    try:
        for _ in track(range(world.n_steps), total=world.n_steps):
            elapsed = perf_counter() - strt
            if world.time_limit is not None and elapsed >= world.time_limit:
                break
            if not world.step():
                break
    except Exception:
        exception = traceback.format_exc()
        failed = True
    elapsed = perf_counter() - strt

    def print_and_log(s):
        world.logdebug(s)
        print(s)

    world.logdebug(f"{pformat(world.stats, compact=True)}")
    world.logdebug(
        f"=================================================\n"
        f"steps: {steps}, levels: {levels}\n"
        f"=================================================="
    )

    save_stats(world=world, log_dir=log_dir, params=params)

    if len(world.saved_contracts) > 0:
        data = pd.DataFrame(world.saved_contracts)
        data = data.sort_values(["delivery_time"])
        data = data.loc[
            data.signed_at >= 0,
            [
                "seller_type",
                "buyer_type",
                "seller_name",
                "buyer_name",
                "delivery_time",
                "unit_price",
                "quantity",
                "product_name",
                "n_neg_steps",
                "signed_at",
            ],
        ]
        data.columns = [
            "seller_type",
            "buyer_type",
            "seller",
            "buyer",
            "t",
            "price",
            "q",
            "product",
            "steps",
            "signed",
        ]
        print_and_log(tabulate(data, headers="keys", tablefmt="psql"))

        data["product_id"] = np.array([_.id for _ in data["product"].values])
        d2 = (
            data.loc[(~(data["signed"].isnull())) & (data["signed"] > -1), :]
            .groupby(["product_id"])
            .apply(
                lambda x: pd.DataFrame(
                    [
                        {
                            "uprice": np.sum(x["price"] * x["q"]) / np.sum(x["q"]),
                            "quantity": np.sum(x["q"]),
                        }
                    ]
                )
            )
        )
        d2 = d2.reset_index().sort_values(["product_id"])
        products = dict(zip([_.id for _ in world.products], world.products, strict=False))
        d2["Product"] = np.array([products[_] for _ in d2["product_id"].values])
        d2 = d2.loc[:, ["Product", "uprice", "quantity"]]
        d2.columns = ["Product", "Avg. Unit Price", "Total Quantity"]
        print_and_log(tabulate(d2, headers="keys", tablefmt="psql"))

        n_executed = sum(world.stats["n_contracts_executed"])
        n_negs = sum(world.stats["n_negotiations"])
        n_contracts = len(world.saved_contracts)
        try:
            agent_scores = sorted(
                ([_.name, world.a2f[_.id].total_balance] for _ in world.agents.values() if isinstance(_, FactoryManager)),
                key=lambda x: x[1],
                reverse=True,
            )
            agent_scores = pd.DataFrame(data=np.array(agent_scores), columns=["Agent", "Final Balance"])
            print_and_log(tabulate(agent_scores, headers="keys", tablefmt="psql"))
        except Exception:
            pass
        winners = [f"{_.name} gaining {world.a2f[_.id].total_balance / world.a2f[_.id].initial_balance - 1.0:0.0%}" for _ in world.winners]
        print_and_log(
            f"{n_contracts} contracts :-) [N. Negotiations: {n_negs}, Agreement Rate: "
            f"{world.agreement_rate:0.0%}]"
            f" (rounds/successful negotiation: {world.n_negotiation_rounds_successful:5.2f}, "
            f"rounds/broken negotiation: {world.n_negotiation_rounds_failed:5.2f})"
        )
        total = (
            world.contract_dropping_fraction
            + world.contract_nullification_fraction
            + world.contract_err_fraction
            + world.breach_fraction
            + world.contract_execution_fraction
        )
        n_cancelled = int(round(n_contracts * world.cancellation_rate))
        n_signed = n_contracts - n_cancelled
        n_dropped = int(round(n_signed * world.contract_dropping_fraction))
        n_nullified = int(round(n_signed * world.contract_nullification_fraction))
        n_erred = int(round(n_signed * world.contract_err_fraction))
        n_breached = int(round(n_signed * world.breach_fraction))
        n_executed = int(round(n_signed * world.contract_execution_fraction))

        print_and_log(
            f"Cancelled: {world.cancellation_rate:0.1%}, "
            f"Executed: {world.contract_execution_fraction:0.1%}"
            f", Breached: {world.breach_fraction:0.1%}"
            f", Erred: {world.contract_err_fraction:0.1%}"
            f", Nullified: {world.contract_nullification_fraction:0.1%}"
            f", Dropped: {world.contract_dropping_fraction:0.1%}"
            f" (Sum:{total: 0.2%})\n"
            f"Negotiated: {n_negs} Concluded: {n_contracts} Signed: {n_signed} Dropped: {n_dropped}  "
            f"Nullified: {n_nullified} "
            f"Erred {n_erred} Breached {n_breached} (b. level {world.breach_level:0.1%}) => Executed: {n_executed}\n"
            f"Business size: "
            f"{world.business_size}\n"
            f"Winners: {winners}\n"
            f"Running Time {humanize_time(elapsed)}"
        )
    else:
        print_and_log("No contracts! :-(")
        print_and_log(f"Running Time {humanize_time(elapsed)}")

    if failed and exception:
        print(exception)
        world.logdebug(exception)
        print(f"FAILED at step {world.current_step} of {world.n_steps}\n")
    # else:
    #     save_run_info(world.name, log_path=log_dir)


@main.command(help="Run an SCML2020 world simulation")  # type: ignore
@click.option("--steps", default=10, type=int, help="Number of steps.")
@click.option(
    "--competitors",
    default=DEFAULT_STD_OLD,
    help="A semicolon (;) separated list of agent types to use for the competition.",
)
@click.option(
    "--log",
    type=click.Path(file_okay=False, dir_okay=True),
    default=default_world_path(),
    help="Default location to save logs (A folder will be created under it)",
)
@click.option("--time", "-t", default=-1, type=int, help="Allowed time for the simulation")
@click.option(
    "--log-ufuns/--no-ufun-logs",
    default=False,
    help="Log ufuns into their own CSV file. Only effective if --debug is given",
)
@click.option(
    "--log-negs/--no-neg-logs",
    default=True,
    help="Log all negotiations. Only effective if --debug is given",
)
@click.option(
    "--compact/--debug",
    default=False,
    help="If True, effort is exerted to reduce the memory footprint whichincludes reducing logs dramatically.",
)
@click.option(
    "--show-contracts/--no-contracts",
    default=True,
    help="Show or do not show all signed contracts",
)
@click.option(
    "--raise-exceptions/--ignore-exceptions",
    default=True,
    help="Whether to ignore agent exceptions",
)
@click.option(
    "--path",
    default="",
    help="A path to be added to PYTHONPATH in which all competitors are stored. You can path a : separated list of "
    "paths on linux/mac and a ; separated list in windows",
)
@click.option(
    "--world-config",
    type=click.Path(dir_okay=False, file_okay=True),
    default=None,
    multiple=False,
    help="A file to load extra configuration parameters for world simulations from.",
)
@click_config_file.configuration_option()
def run2020(
    steps,
    time,
    competitors,
    log,
    compact,
    log_ufuns,
    log_negs,
    raise_exceptions,
    path,
    world_config,
    show_contracts,
):
    if time <= 0:
        time = None
    kwargs = {"n_steps": steps}
    if world_config is not None and len(world_config) > 0:
        for wc in world_config:
            kwargs.update(load(wc))
    if len(path) > 0:
        sys.path.append(path)

    params = kwargs

    if compact:
        log_ufuns = False
        log_negs = False

    log_dir = _path(log)

    world_name = unique_name(base="scml2020", add_time=True, rand_digits=0)
    log_dir = log_dir / world_name
    log_dir = log_dir.absolute()
    os.makedirs(log_dir, exist_ok=True)

    exception = None

    def _no_default(s):
        return not (s.startswith("scml.scml2020.agents."))

    all_competitors = competitors.split(";")
    for i, cp in enumerate(all_competitors):
        if "." not in cp:
            all_competitors[i] = "scml.scml2020.agents." + cp
    all_competitors_params = [{} for _ in all_competitors]
    world = SCML2020World(
        **SCML2020World.generate(
            time_limit=time,
            compact=compact,
            log_ufuns=log_ufuns,
            agent_types=all_competitors,
            agent_params=all_competitors_params,
            log_negotiations=log_negs,
            log_folder=log_dir,
            name=world_name,
            ignore_agent_exceptions=not raise_exceptions,
            ignore_contract_execution_exceptions=not raise_exceptions,
            ignore_simulation_exceptions=not raise_exceptions,
            ignore_negotiation_exceptions=not raise_exceptions,
            **kwargs,  # type: ignore
        )
    )
    failed = False
    strt = perf_counter()
    try:
        for _ in track(range(world.n_steps), total=world.n_steps):
            elapsed = perf_counter() - strt
            if world.time_limit is not None and elapsed >= world.time_limit:
                break
            if not world.step():
                break
    except Exception:
        exception = traceback.format_exc()
        failed = True
    elapsed = perf_counter() - strt

    def print_and_log(s):
        world.logdebug(s)
        print(s)

    world.logdebug(f"{pformat(world.stats, compact=True)}")
    world.logdebug(
        f"=================================================\n"
        f"steps: {steps}, time: {time}\n"
        f"=================================================="
    )

    save_stats(world=world, log_dir=log_dir, params=params)

    if len(world.saved_contracts) > 0:
        data = pd.DataFrame(world.saved_contracts)
        data = data.sort_values(["delivery_time"])
        data = data.loc[
            data.signed_at >= 0,
            [
                "seller_name",
                "buyer_name",
                "delivery_time",
                "unit_price",
                "quantity",
                "product_name",
                "n_neg_steps",
                "signed_at",
                "executed_at",
            ],
        ]
        data.columns = [
            "seller",
            "buyer",
            "t",
            "price",
            "q",
            "product",
            "steps",
            "signed",
            "executed",
        ]
        if show_contracts:
            print_and_log(tabulate(data, headers="keys", tablefmt="psql"))

        d2 = (
            data.loc[(~(data["executed"].isnull())) & (data["executed"] > -1), :]
            .groupby(["product"])
            .apply(
                lambda x: pd.DataFrame(
                    [
                        {
                            "uprice": np.sum(x["price"] * x["q"]) / np.sum(x["q"]),
                            "quantity": np.sum(x["q"]),
                        }
                    ]
                )
            )
        )
        d2 = d2.reset_index().sort_values(["product"])
        d2["Catalog"] = world.catalog_prices[d2["product"].str.slice(start=-1).astype(int).values]
        d2["Trading"] = world.trading_prices[d2["product"].str.slice(start=-1).astype(int).values]
        d2["Product"] = d2["product"]
        d2 = d2.loc[:, ["Product", "quantity", "uprice", "Catalog", "Trading"]]

        d2.columns = ["Product", "Quantity", "Avg. Price", "Catalog", "Trading"]
        print_and_log(tabulate(d2, headers="keys", tablefmt="psql"))

        n_executed = sum(world.stats["n_contracts_executed"])
        n_negs = sum(world.stats["n_negotiations"])
        n_contracts = len(world.saved_contracts)
        try:
            agent_scores = sorted(
                ([_.name, world.a2f[_.id].current_balance] for _ in world.agents.values() if isinstance(_, SCML2020Agent)),
                key=lambda x: x[1],
                reverse=True,
            )
            agent_scores = pd.DataFrame(data=np.array(agent_scores), columns=["Agent", "Final Balance"])
            print_and_log(tabulate(agent_scores, headers="keys", tablefmt="psql"))
        except Exception:
            pass
        winners = [
            f"{_.name} gaining {world.a2f[_.id].current_balance / world.a2f[_.id].initial_balance - 1.0:0.0%}" for _ in world.winners
        ]
        print_and_log(
            f"{n_contracts} contracts :-) [N. Negotiations: {n_negs}, Agreement Rate: "
            f"{world.agreement_fraction:0.0%}]"
            f" (rounds/successful negotiation: {world.n_negotiation_rounds_successful:5.2f}, "
            f"rounds/broken negotiation: {world.n_negotiation_rounds_failed:5.2f})"
        )
        total = (
            world.contract_dropping_fraction
            + world.contract_nullification_fraction
            + world.contract_err_fraction
            + world.breach_fraction
            + world.contract_execution_fraction
        )
        n_cancelled = int(round(n_contracts * world.cancellation_rate)) if n_negs > 0 else 0
        n_signed = n_contracts - n_cancelled
        n_dropped = int(round(n_signed * world.contract_dropping_fraction))
        n_nullified = int(round(n_signed * world.contract_nullification_fraction))
        n_erred = int(round(n_signed * world.contract_err_fraction))
        n_breached = int(round(n_signed * world.breach_fraction))
        n_executed = int(round(n_signed * world.contract_execution_fraction))
        exogenous = [_ for _ in world.saved_contracts if any(is_system_agent(a) for a in _contract_partners(_))]
        negotiated = [_ for _ in world.saved_contracts if all(not is_system_agent(a) for a in _contract_partners(_))]
        n_exogenous = len(exogenous)
        n_negotiated = len(negotiated)
        n_exogenous_signed = len([_ for _ in exogenous if _["signed_at"] >= 0])
        n_negotiated_signed = len([_ for _ in negotiated if _["signed_at"] >= 0])
        print_and_log(
            f"Exogenous Contracts : {n_exogenous} of which {n_exogenous_signed} "
            f" were signed ({n_exogenous_signed / n_exogenous if n_exogenous != 0 else 0: 0.1%})"
        )
        print_and_log(
            f"Negotiated Contracts: {n_negotiated} of which {n_negotiated_signed} "
            f" were signed ({n_negotiated_signed / n_negotiated if n_negotiated != 0 else 0: 0.1%})"
        )
        print_and_log(
            f"All Contracts       : {n_exogenous + n_negotiated} of which {n_exogenous_signed + n_negotiated_signed} "
            f" were signed ({1 - world.cancellation_rate:0.1%})"
        )
        print_and_log(
            f"Executed: {world.contract_execution_fraction:0.1%}"
            f", Breached: {world.breach_fraction:0.1%}"
            f", Erred: {world.contract_err_fraction:0.1%}"
            f", Nullified: {world.contract_nullification_fraction:0.1%}"
            f", Dropped: {world.contract_dropping_fraction:0.1%}"
            f" (Sum:{total: 0.0%})\n"
            f"Negotiated: {n_negs} Concluded: {n_contracts} Signed: {n_signed} Dropped: {n_dropped}  "
            f"Nullified: {n_nullified} "
            f"Erred {n_erred} Breached {n_breached} (b. level {world.breach_level:0.1%}) => Executed: {n_executed}\n"
            f"Business size: "
            f"{world.business_size}\n"
            f"Welfare (Excluding Bankrupt): {world.welfare(False)} ({world.relative_welfare(False):5.03%}), "
            f"Welfare (Including Bankrupt): {world.welfare(True)} ({world.relative_welfare(True):5.03%})\n"
            f"Productivity: {world.productivity:5.03%} ({world.relative_productivity:4.03%}), "
            f"Bankrupted Agents: {world.num_bankrupt} ({world.bankruptcy_rate:5.03%})\n"
            f"Winners: {winners}\n"
            f"Running Time {humanize_time(elapsed)}"
        )
    else:
        print_and_log("No contracts! :-(")
        print_and_log(f"Running Time {humanize_time(elapsed)}")

    if failed and exception:
        print(exception)
        world.logdebug(exception)
        print(f"FAILED at step {world.current_step} of {world.n_steps}\n")
    else:
        save_run_info(world.name, log_dir, "world")


@main.command(help="Run an SCML2021 world simulation")  # type: ignore
@click.option("--steps", default=10, type=int, help="Number of steps.")
@click.option(
    "--competitors",
    default=None,
    help="A semicolon (;) separated list of agent types to use for the competition.",
)
@click.option(
    "--log",
    type=click.Path(file_okay=False, dir_okay=True),
    default=default_world_path(),
    help="Default location to save logs (A folder will be created under it)",
)
@click.option("--time", "-t", default=-1, type=int, help="Allowed time for the simulation")
@click.option(
    "--log-ufuns/--no-ufun-logs",
    default=False,
    help="Log ufuns into their own CSV file. Only effective if --debug is given",
)
@click.option(
    "--log-negs/--no-neg-logs",
    default=True,
    help="Log all negotiations. Only effective if --debug is given",
)
@click.option(
    "--compact/--debug",
    default=False,
    help="If True, effort is exerted to reduce the memory footprint whichincludes reducing logs dramatically.",
)
@click.option(
    "--show-contracts/--no-contracts",
    default=True,
    help="Show or do not show all signed contracts",
)
@click.option(
    "--raise-exceptions/--ignore-exceptions",
    default=True,
    help="Whether to ignore agent exceptions",
)
@click.option(
    "--oneshot/--multishot",
    default=False,
    help="Whether to run a one-shot game or a standard/collusion game",
)
@click.option(
    "--path",
    default="",
    help="A path to be added to PYTHONPATH in which all competitors are stored. You can path a : separated list of "
    "paths on linux/mac and a ; separated list in windows",
)
@click.option(
    "--name",
    default="",
    help="World name. Used as the folder name in which it will be saved",
)
@click.option(
    "--world-config",
    type=click.Path(dir_okay=False, file_okay=True),
    default=None,
    multiple=False,
    help="A file to load extra configuration parameters for world simulations from.",
)
@click.option(
    "--method",
    type=click.Choice(["guaranteed_profit", "profitable"]),
    default="profitable",
    help="The method used for world generation",
)
@click_config_file.configuration_option()
def run2021(
    steps,
    time,
    competitors,
    log,
    compact,
    log_ufuns,
    log_negs,
    raise_exceptions,
    path,
    world_config,
    show_contracts,
    oneshot,
    name,
    method,
):
    if not competitors:
        competitors = (
            (DEFAULT_ONESHOT + ";" + ";".join(DEFAULT_ONESHOT_NONCOMPETITORS))
            if oneshot
            else (DEFAULT_STD_2021 + ";" + ";".join(DEFAULT_2021_NONCOMPETITORS))
        )
    world_type = SCML2021OneShotWorld if oneshot else SCML2021World
    if time <= 0:
        time = None
    kwargs = {"n_steps": steps}
    if world_config is not None and len(world_config) > 0:
        for wc in world_config:
            kwargs.update(load(wc))
    if len(path) > 0:
        sys.path.append(path)

    params = kwargs

    if compact:
        log_ufuns = False
        log_negs = False

    log_dir = _path(log)

    world_name = name if name else unique_name(base=f"scml2020{'oneshot' if oneshot else ''}", add_time=True, rand_digits=0)
    log_dir = log_dir / world_name
    log_dir = log_dir.absolute()
    os.makedirs(log_dir, exist_ok=True)

    exception = None

    def _no_default(s):
        return (not oneshot and not (s.startswith("scml.scml2020.agents."))) or (oneshot and not (s.startswith("scml.oneshot.agents.")))

    all_competitors = competitors.split(";")
    for i, cp in enumerate(all_competitors):
        if "." not in cp:
            if oneshot:
                all_competitors[i] = "scml.oneshot.agents." + cp
            else:
                all_competitors[i] = "scml.scml2020.agents." + cp
    all_competitors_params = [{} for _ in all_competitors]
    world = world_type(
        **world_type.generate(
            time_limit=time,
            compact=compact,
            log_ufuns=log_ufuns,
            agent_types=all_competitors,  # type: ignore
            agent_params=all_competitors_params,
            log_negotiations=log_negs,
            log_folder=log_dir,
            name=world_name,
            ignore_agent_exceptions=not raise_exceptions,
            ignore_contract_execution_exceptions=not raise_exceptions,
            ignore_simulation_exceptions=not raise_exceptions,
            ignore_negotiation_exceptions=not raise_exceptions,
            exogenous_generation_method=method,
            **kwargs,  # type: ignore
        )
    )
    failed = False
    strt = perf_counter()
    try:
        for _ in track(range(world.n_steps), total=world.n_steps):
            elapsed = perf_counter() - strt
            if world.time_limit is not None and elapsed >= world.time_limit:
                break
            if not world.step():
                break
    except Exception:
        exception = traceback.format_exc()
        failed = True
    elapsed = perf_counter() - strt

    def print_and_log(s):
        world.logdebug(s)
        print(s)

    world.logdebug(f"{pformat(world.stats, compact=True)}")
    world.logdebug(
        f"=================================================\n"
        f"steps: {steps}, time: {time}\n"
        f"=================================================="
    )

    save_stats(world=world, log_dir=log_dir, params=params)

    if len(world.saved_contracts) > 0:
        data = pd.DataFrame(world.saved_contracts)
        data = data.sort_values(["delivery_time"])
        data = data.loc[
            data.signed_at >= 0,
            [
                "seller_name",
                "buyer_name",
                "delivery_time",
                "unit_price",
                "quantity",
                "product_name",
                "n_neg_steps",
                "signed_at",
                "executed_at",
            ],
        ]
        data.columns = [
            "seller",
            "buyer",
            "t",
            "price",
            "q",
            "product",
            "steps",
            "signed",
            "executed",
        ]
        data["executed"] = data["signed"] = data["t"]
        if show_contracts:
            print_and_log(tabulate(data, headers="keys", tablefmt="psql"))

        d2 = (
            data.loc[(~(data["executed"].isnull())) & (data["executed"] > -1), :]
            .groupby(["product"])
            .apply(
                lambda x: pd.DataFrame(
                    [
                        {
                            "uprice": np.sum(x["price"] * x["q"]) / np.sum(x["q"]),
                            "quantity": np.sum(x["q"]),
                        }
                    ]
                )
            )
        )
        d2 = d2.reset_index().sort_values(["product"])
        d2["Catalog"] = world.catalog_prices[d2["product"].str.slice(start=-1).astype(int).values]
        d2["Trading"] = world.trading_prices[d2["product"].str.slice(start=-1).astype(int).values]
        d2["Product"] = d2["product"]
        d2 = d2.loc[:, ["Product", "quantity", "uprice", "Catalog", "Trading"]]

        d2.columns = ["Product", "Quantity", "Avg. Price", "Catalog", "Trading"]
        print_and_log(tabulate(d2, headers="keys", tablefmt="psql"))

        n_executed = sum(world.stats["n_contracts_executed"])
        n_negs = sum(world.stats["n_negotiations"])
        n_contracts = len(world.saved_contracts)
        try:
            agent_scores = sorted(
                ([_.name, world.scores()[_.id]] for _ in world.agents.values() if not is_system_agent(_.id)),
                key=lambda x: x[1],
                reverse=True,
            )
            agent_scores = pd.DataFrame(data=np.array(agent_scores), columns=["Agent", "Final Balance"])
            print_and_log(tabulate(agent_scores, headers="keys", tablefmt="psql"))
        except Exception:
            pass
        winners = [f"{_.name} gaining {world.scores()[_.id]}" for _ in world.winners]
        print_and_log(
            f"{n_contracts} contracts :-) [N. Negotiations: {n_negs}, Agreement Rate: "
            f"{world.agreement_fraction:0.0%}]"
            f" (rounds/successful negotiation: {world.n_negotiation_rounds_successful:5.2f}, "
            f"rounds/broken negotiation: {world.n_negotiation_rounds_failed:5.2f})"
        )
        total = (
            world.contract_dropping_fraction
            + world.contract_nullification_fraction
            + world.contract_err_fraction
            + world.breach_fraction
            + world.contract_execution_fraction
        )
        n_cancelled = int(round(n_contracts * world.cancellation_rate)) if n_negs > 0 else 0
        n_signed = n_contracts - n_cancelled
        n_dropped = int(round(n_signed * world.contract_dropping_fraction))
        n_nullified = int(round(n_signed * world.contract_nullification_fraction))
        n_erred = int(round(n_signed * world.contract_err_fraction))
        n_breached = int(round(n_signed * world.breach_fraction))
        n_executed = int(round(n_signed * world.contract_execution_fraction))
        exogenous = [_ for _ in world.saved_contracts if any(is_system_agent(a) for a in _contract_partners(_))]
        negotiated = [_ for _ in world.saved_contracts if all(not is_system_agent(a) for a in _contract_partners(_))]
        n_exogenous = len(exogenous)
        n_negotiated = len(negotiated)
        n_exogenous_signed = len([_ for _ in exogenous if _["signed_at"] >= 0])
        n_negotiated_signed = len([_ for _ in negotiated if _["signed_at"] >= 0])
        print_and_log(
            f"Exogenous Contracts : {n_exogenous} of which {n_exogenous_signed} "
            f" were signed ({n_exogenous_signed / n_exogenous if n_exogenous != 0 else 0: 0.1%})"
        )
        print_and_log(
            f"Negotiated Contracts: {n_negotiated} of which {n_negotiated_signed} "
            f" were signed ({n_negotiated_signed / n_negotiated if n_negotiated != 0 else 0: 0.1%})"
        )
        print_and_log(
            f"All Contracts       : {n_exogenous + n_negotiated} of which {n_exogenous_signed + n_negotiated_signed} "
            f" were signed ({1 - world.cancellation_rate:0.1%})"
        )
        print_and_log(
            f"Executed: {world.contract_execution_fraction:0.1%}"
            f", Breached: {world.breach_fraction:0.1%}"
            f", Erred: {world.contract_err_fraction:0.1%}"
            f", Nullified: {world.contract_nullification_fraction:0.1%}"
            f", Dropped: {world.contract_dropping_fraction:0.1%}"
            f" (Sum:{total: 0.0%})\n"
            f"Negotiated: {n_negs} Concluded: {n_contracts} Signed: {n_signed} Dropped: {n_dropped}  "
            f"Nullified: {n_nullified} "
            f"Erred {n_erred} Breached {n_breached} (b. level {world.breach_level:0.1%}) => Executed: {n_executed}\n"
            f"Business size: "
            f"{world.business_size}\n"
            f"Welfare: {world.welfare(True)} ({world.relative_welfare(True):5.03%})\n"
            f"Winners: {winners}\n"
            f"Running Time {humanize_time(elapsed)}"
        )
    else:
        print_and_log("No contracts! :-(")
        print_and_log(f"Running Time {humanize_time(elapsed)}")

    if failed and exception:
        print(exception)
        world.logdebug(exception)
        print(f"FAILED at step {world.current_step} of {world.n_steps}\n")
    else:
        save_run_info(world.name, log_dir, "world")


@main.command(help="Run an SCML2022 world simulation")  # type: ignore
@click.option("--steps", default=10, type=int, help="Number of steps.")
@click.option(
    "--competitors",
    default=None,
    help="A semicolon (;) separated list of agent types to use for the competition.",
)
@click.option(
    "--log",
    type=click.Path(file_okay=False, dir_okay=True),
    default=default_world_path(),
    help="Default location to save logs (A folder will be created under it)",
)
@click.option("--time", "-t", default=-1, type=int, help="Allowed time for the simulation")
@click.option(
    "--log-ufuns/--no-ufun-logs",
    default=False,
    help="Log ufuns into their own CSV file. Only effective if --debug is given",
)
@click.option(
    "--log-negs/--no-neg-logs",
    default=True,
    help="Log all negotiations. Only effective if --debug is given",
)
@click.option(
    "--compact/--debug",
    default=False,
    help="If True, effort is exerted to reduce the memory footprint whichincludes reducing logs dramatically.",
)
@click.option(
    "--show-contracts/--no-contracts",
    default=True,
    help="Show or do not show all signed contracts",
)
@click.option(
    "--raise-exceptions/--ignore-exceptions",
    default=True,
    help="Whether to ignore agent exceptions",
)
@click.option(
    "--oneshot/--multishot",
    default=False,
    help="Whether to run a one-shot game or a standard/collusion game",
)
@click.option(
    "--path",
    default="",
    help="A path to be added to PYTHONPATH in which all competitors are stored. You can path a : separated list of "
    "paths on linux/mac and a ; separated list in windows",
)
@click.option(
    "--name",
    default="",
    help="World name. Used as the folder name in which it will be saved",
)
@click.option(
    "--world-config",
    type=click.Path(dir_okay=False, file_okay=True),
    default=None,
    multiple=False,
    help="A file to load extra configuration parameters for world simulations from.",
)
@click.option(
    "--method",
    type=click.Choice(["guaranteed_profit", "profitable"]),
    default="profitable",
    help="The method used for world generation",
)
@click_config_file.configuration_option()
def run2022(
    steps,
    time,
    competitors,
    log,
    compact,
    log_ufuns,
    log_negs,
    raise_exceptions,
    path,
    world_config,
    show_contracts,
    oneshot,
    name,
    method,
):
    if not competitors:
        competitors = (
            (DEFAULT_ONESHOT + ";" + ";".join(DEFAULT_ONESHOT_NONCOMPETITORS))
            if oneshot
            else (DEFAULT_STD_OLD + ";" + ";".join(DEFAULT_STD_NONCOMPETITORS_OLD))
        )
    world_type = SCML2022OneShotWorld if oneshot else SCML2022World
    if time <= 0:
        time = None
    kwargs = {"n_steps": steps}
    if world_config is not None and len(world_config) > 0:
        for wc in world_config:
            kwargs.update(load(wc))
    if len(path) > 0:
        sys.path.append(path)

    params = kwargs

    if compact:
        log_ufuns = False
        log_negs = False

    log_dir = _path(log)

    world_name = name if name else unique_name(base=f"scml2020{'oneshot' if oneshot else ''}", add_time=True, rand_digits=0)
    log_dir = log_dir / world_name
    log_dir = log_dir.absolute()
    os.makedirs(log_dir, exist_ok=True)

    exception = None

    def _no_default(s):
        return (not oneshot and not (s.startswith("scml.scml2020.agents."))) or (oneshot and not (s.startswith("scml.oneshot.agents.")))

    all_competitors = competitors.split(";")
    for i, cp in enumerate(all_competitors):
        if "." not in cp:
            if oneshot:
                all_competitors[i] = "scml.oneshot.agents." + cp
            else:
                all_competitors[i] = "scml.scml2020.agents." + cp
    all_competitors_params = [{} for _ in all_competitors]
    world = world_type(
        **world_type.generate(
            time_limit=time,
            compact=compact,
            log_ufuns=log_ufuns,
            agent_types=all_competitors,  # type: ignore
            agent_params=all_competitors_params,
            log_negotiations=log_negs,
            log_folder=log_dir,
            name=world_name,
            ignore_agent_exceptions=not raise_exceptions,
            ignore_contract_execution_exceptions=not raise_exceptions,
            ignore_simulation_exceptions=not raise_exceptions,
            ignore_negotiation_exceptions=not raise_exceptions,
            exogenous_generation_method=method,
            **kwargs,  # type: ignore
        )
    )
    failed = False
    strt = perf_counter()
    try:
        for _ in track(range(world.n_steps), total=world.n_steps):
            elapsed = perf_counter() - strt
            if world.time_limit is not None and elapsed >= world.time_limit:
                break
            if not world.step():
                break
    except Exception:
        exception = traceback.format_exc()
        failed = True
    elapsed = perf_counter() - strt

    def print_and_log(s):
        world.logdebug(s)
        print(s)

    world.logdebug(f"{pformat(world.stats, compact=True)}")
    world.logdebug(
        f"=================================================\n"
        f"steps: {steps}, time: {time}\n"
        f"=================================================="
    )

    save_stats(world=world, log_dir=log_dir, params=params)

    if len(world.saved_contracts) > 0:
        data = pd.DataFrame(world.saved_contracts)
        data = data.sort_values(["delivery_time"])
        data = data.loc[
            data.signed_at >= 0,
            [
                "seller_name",
                "buyer_name",
                "delivery_time",
                "unit_price",
                "quantity",
                "product_name",
                "n_neg_steps",
                "signed_at",
                "executed_at",
            ],
        ]
        data.columns = [
            "seller",
            "buyer",
            "t",
            "price",
            "q",
            "product",
            "steps",
            "signed",
            "executed",
        ]
        data["executed"] = data["signed"] = data["t"]
        if show_contracts:
            print_and_log(tabulate(data, headers="keys", tablefmt="psql"))

        d2 = (
            data.loc[(~(data["executed"].isnull())) & (data["executed"] > -1), :]
            .groupby(["product"])
            .apply(
                lambda x: pd.DataFrame(
                    [
                        {
                            "uprice": np.sum(x["price"] * x["q"]) / np.sum(x["q"]),
                            "quantity": np.sum(x["q"]),
                        }
                    ]
                )
            )
        )
        d2 = d2.reset_index().sort_values(["product"])
        d2["Catalog"] = world.catalog_prices[d2["product"].str.slice(start=-1).astype(int).values]
        d2["Trading"] = world.trading_prices[d2["product"].str.slice(start=-1).astype(int).values]
        d2["Product"] = d2["product"]
        d2 = d2.loc[:, ["Product", "quantity", "uprice", "Catalog", "Trading"]]

        d2.columns = ["Product", "Quantity", "Avg. Price", "Catalog", "Trading"]
        print_and_log(tabulate(d2, headers="keys", tablefmt="psql"))

        n_executed = sum(world.stats["n_contracts_executed"])
        n_negs = sum(world.stats["n_negotiations"])
        n_contracts = len(world.saved_contracts)
        try:
            agent_scores = sorted(
                ([_.name, world.scores()[_.id]] for _ in world.agents.values() if not is_system_agent(_.id)),
                key=lambda x: x[1],
                reverse=True,
            )
            agent_scores = pd.DataFrame(data=np.array(agent_scores), columns=["Agent", "Final Balance"])
            print_and_log(tabulate(agent_scores, headers="keys", tablefmt="psql"))
        except Exception:
            pass
        winners = [f"{_.name} gaining {world.scores()[_.id]}" for _ in world.winners]
        print_and_log(
            f"{n_contracts} contracts :-) [N. Negotiations: {n_negs}, Agreement Rate: "
            f"{world.agreement_fraction:0.0%}]"
            f" (rounds/successful negotiation: {world.n_negotiation_rounds_successful:5.2f}, "
            f"rounds/broken negotiation: {world.n_negotiation_rounds_failed:5.2f})"
        )
        total = (
            world.contract_dropping_fraction
            + world.contract_nullification_fraction
            + world.contract_err_fraction
            + world.breach_fraction
            + world.contract_execution_fraction
        )
        n_cancelled = int(round(n_contracts * world.cancellation_rate)) if n_negs > 0 else 0
        n_signed = n_contracts - n_cancelled
        n_dropped = int(round(n_signed * world.contract_dropping_fraction))
        n_nullified = int(round(n_signed * world.contract_nullification_fraction))
        n_erred = int(round(n_signed * world.contract_err_fraction))
        n_breached = int(round(n_signed * world.breach_fraction))
        n_executed = int(round(n_signed * world.contract_execution_fraction))
        exogenous = [_ for _ in world.saved_contracts if any(is_system_agent(a) for a in _contract_partners(_))]
        negotiated = [_ for _ in world.saved_contracts if all(not is_system_agent(a) for a in _contract_partners(_))]
        n_exogenous = len(exogenous)
        n_negotiated = len(negotiated)
        n_exogenous_signed = len([_ for _ in exogenous if _["signed_at"] >= 0])
        n_negotiated_signed = len([_ for _ in negotiated if _["signed_at"] >= 0])
        print_and_log(
            f"Exogenous Contracts : {n_exogenous} of which {n_exogenous_signed} "
            f" were signed ({n_exogenous_signed / n_exogenous if n_exogenous != 0 else 0: 0.1%})"
        )
        print_and_log(
            f"Negotiated Contracts: {n_negotiated} of which {n_negotiated_signed} "
            f" were signed ({n_negotiated_signed / n_negotiated if n_negotiated != 0 else 0: 0.1%})"
        )
        print_and_log(
            f"All Contracts       : {n_exogenous + n_negotiated} of which {n_exogenous_signed + n_negotiated_signed} "
            f" were signed ({1 - world.cancellation_rate:0.1%})"
        )
        print_and_log(
            f"Executed: {world.contract_execution_fraction:0.1%}"
            f", Breached: {world.breach_fraction:0.1%}"
            f", Erred: {world.contract_err_fraction:0.1%}"
            f", Nullified: {world.contract_nullification_fraction:0.1%}"
            f", Dropped: {world.contract_dropping_fraction:0.1%}"
            f" (Sum:{total: 0.0%})\n"
            f"Negotiated: {n_negs} Concluded: {n_contracts} Signed: {n_signed} Dropped: {n_dropped}  "
            f"Nullified: {n_nullified} "
            f"Erred {n_erred} Breached {n_breached} (b. level {world.breach_level:0.1%}) => Executed: {n_executed}\n"
            f"Business size: "
            f"{world.business_size}\n"
            f"Welfare: {world.welfare(True)} ({world.relative_welfare(True):5.03%})\n"
            f"Winners: {winners}\n"
            f"Running Time {humanize_time(elapsed)}"
        )
    else:
        print_and_log("No contracts! :-(")
        print_and_log(f"Running Time {humanize_time(elapsed)}")

    if failed and exception:
        print(exception)
        world.logdebug(exception)
        print(f"FAILED at step {world.current_step} of {world.n_steps}\n")
    else:
        save_run_info(world.name, log_dir, "world")


@main.command(help="Run an SCML2023 world simulation")  # type: ignore
@click.option("--steps", default=10, type=int, help="Number of steps.")
@click.option(
    "--competitors",
    default=None,
    help="A semicolon (;) separated list of agent types to use for the competition.",
)
@click.option(
    "--log",
    type=click.Path(file_okay=False, dir_okay=True),
    default=default_world_path(),
    help="Default location to save logs (A folder will be created under it)",
)
@click.option("--time", "-t", default=-1, type=int, help="Allowed time for the simulation")
@click.option(
    "--log-ufuns/--no-ufun-logs",
    default=False,
    help="Log ufuns into their own CSV file. Only effective if --debug is given",
)
@click.option(
    "--log-negs/--no-neg-logs",
    default=True,
    help="Log all negotiations. Only effective if --debug is given",
)
@click.option(
    "--compact/--debug",
    default=False,
    help="If True, effort is exerted to reduce the memory footprint whichincludes reducing logs dramatically.",
)
@click.option(
    "--show-contracts/--no-contracts",
    default=True,
    help="Show or do not show all signed contracts",
)
@click.option(
    "--raise-exceptions/--ignore-exceptions",
    default=True,
    help="Whether to ignore agent exceptions",
)
@click.option(
    "--oneshot/--multishot",
    default=False,
    help="Whether to run a one-shot game or a standard/collusion game",
)
@click.option(
    "--path",
    default="",
    help="A path to be added to PYTHONPATH in which all competitors are stored. You can path a : separated list of "
    "paths on linux/mac and a ; separated list in windows",
)
@click.option(
    "--name",
    default="",
    help="World name. Used as the folder name in which it will be saved",
)
@click.option(
    "--world-config",
    type=click.Path(dir_okay=False, file_okay=True),
    default=None,
    multiple=False,
    help="A file to load extra configuration parameters for world simulations from.",
)
@click.option(
    "--method",
    type=click.Choice(["guaranteed_profit", "profitable"]),
    default="profitable",
    help="The method used for world generation",
)
@click_config_file.configuration_option()
def run2023(
    steps,
    time,
    competitors,
    log,
    compact,
    log_ufuns,
    log_negs,
    raise_exceptions,
    path,
    world_config,
    show_contracts,
    oneshot,
    name,
    method,
):
    if not competitors:
        competitors = (
            (DEFAULT_ONESHOT + ";" + ";".join(DEFAULT_ONESHOT_NONCOMPETITORS))
            if oneshot
            else (DEFAULT_STD_OLD + ";" + ";".join(DEFAULT_STD_NONCOMPETITORS_OLD))
        )
    world_type = SCML2023OneShotWorld if oneshot else SCML2023World
    if time <= 0:
        time = None
    kwargs = {"n_steps": steps}
    if world_config is not None and len(world_config) > 0:
        for wc in world_config:
            kwargs.update(load(wc))
    if len(path) > 0:
        sys.path.append(path)

    params = kwargs

    if compact:
        log_ufuns = False
        log_negs = False

    log_dir = _path(log)

    world_name = name if name else unique_name(base=f"scml2020{'oneshot' if oneshot else ''}", add_time=True, rand_digits=0)
    log_dir = log_dir / world_name
    log_dir = log_dir.absolute()
    os.makedirs(log_dir, exist_ok=True)

    exception = None

    def _no_default(s):
        return (not oneshot and not (s.startswith("scml.scml2020.agents."))) or (oneshot and not (s.startswith("scml.oneshot.agents.")))

    all_competitors = competitors.split(";")
    for i, cp in enumerate(all_competitors):
        if "." not in cp:
            if oneshot:
                all_competitors[i] = "scml.oneshot.agents." + cp
            else:
                all_competitors[i] = "scml.scml2020.agents." + cp
    all_competitors_params = [{} for _ in all_competitors]
    world = world_type(
        **world_type.generate(
            time_limit=time,
            compact=compact,
            log_ufuns=log_ufuns,
            agent_types=all_competitors,  # type: ignore
            agent_params=all_competitors_params,
            log_negotiations=log_negs,
            log_folder=log_dir,
            name=world_name,
            ignore_agent_exceptions=not raise_exceptions,
            ignore_contract_execution_exceptions=not raise_exceptions,
            ignore_simulation_exceptions=not raise_exceptions,
            ignore_negotiation_exceptions=not raise_exceptions,
            exogenous_generation_method=method,
            **kwargs,  # type: ignore
        )
    )
    failed = False
    strt = perf_counter()
    try:
        for _ in track(range(world.n_steps), total=world.n_steps):
            elapsed = perf_counter() - strt
            if world.time_limit is not None and elapsed >= world.time_limit:
                break
            if not world.step():
                break
    except Exception:
        exception = traceback.format_exc()
        failed = True
    elapsed = perf_counter() - strt

    def print_and_log(s):
        world.logdebug(s)
        print(s)

    world.logdebug(f"{pformat(world.stats, compact=True)}")
    world.logdebug(
        f"=================================================\n"
        f"steps: {steps}, time: {time}\n"
        f"=================================================="
    )

    save_stats(world=world, log_dir=log_dir, params=params)

    if len(world.saved_contracts) > 0:
        data = pd.DataFrame(world.saved_contracts)
        data = data.sort_values(["delivery_time"])
        data = data.loc[
            data.signed_at >= 0,
            [
                "seller_name",
                "buyer_name",
                "delivery_time",
                "unit_price",
                "quantity",
                "product_name",
                "n_neg_steps",
                "signed_at",
                "executed_at",
            ],
        ]
        data.columns = [
            "seller",
            "buyer",
            "t",
            "price",
            "q",
            "product",
            "steps",
            "signed",
            "executed",
        ]
        data["executed"] = data["signed"] = data["t"]
        if show_contracts:
            print_and_log(tabulate(data, headers="keys", tablefmt="psql"))

        d2 = (
            data.loc[(~(data["executed"].isnull())) & (data["executed"] > -1), :]
            .groupby(["product"])
            .apply(
                lambda x: pd.DataFrame(
                    [
                        {
                            "uprice": np.sum(x["price"] * x["q"]) / np.sum(x["q"]),
                            "quantity": np.sum(x["q"]),
                        }
                    ]
                )
            )
        )
        d2 = d2.reset_index().sort_values(["product"])
        d2["Catalog"] = world.catalog_prices[d2["product"].str.slice(start=-1).astype(int).values]
        d2["Trading"] = world.trading_prices[d2["product"].str.slice(start=-1).astype(int).values]
        d2["Product"] = d2["product"]
        d2 = d2.loc[:, ["Product", "quantity", "uprice", "Catalog", "Trading"]]

        d2.columns = ["Product", "Quantity", "Avg. Price", "Catalog", "Trading"]
        print_and_log(tabulate(d2, headers="keys", tablefmt="psql"))

        n_executed = sum(world.stats["n_contracts_executed"])
        n_negs = sum(world.stats["n_negotiations"])
        n_contracts = len(world.saved_contracts)
        try:
            agent_scores = sorted(
                ([_.name, world.scores()[_.id]] for _ in world.agents.values() if not is_system_agent(_.id)),
                key=lambda x: x[1],
                reverse=True,
            )
            agent_scores = pd.DataFrame(data=np.array(agent_scores), columns=["Agent", "Final Balance"])
            print_and_log(tabulate(agent_scores, headers="keys", tablefmt="psql"))
        except Exception:
            pass
        winners = [f"{_.name} gaining {world.scores()[_.id]}" for _ in world.winners]
        print_and_log(
            f"{n_contracts} contracts :-) [N. Negotiations: {n_negs}, Agreement Rate: "
            f"{world.agreement_fraction:0.0%}]"
            f" (rounds/successful negotiation: {world.n_negotiation_rounds_successful:5.2f}, "
            f"rounds/broken negotiation: {world.n_negotiation_rounds_failed:5.2f})"
        )
        total = (
            world.contract_dropping_fraction
            + world.contract_nullification_fraction
            + world.contract_err_fraction
            + world.breach_fraction
            + world.contract_execution_fraction
        )
        n_cancelled = int(round(n_contracts * world.cancellation_rate)) if n_negs > 0 else 0
        n_signed = n_contracts - n_cancelled
        n_dropped = int(round(n_signed * world.contract_dropping_fraction))
        n_nullified = int(round(n_signed * world.contract_nullification_fraction))
        n_erred = int(round(n_signed * world.contract_err_fraction))
        n_breached = int(round(n_signed * world.breach_fraction))
        n_executed = int(round(n_signed * world.contract_execution_fraction))
        exogenous = [_ for _ in world.saved_contracts if any(is_system_agent(a) for a in _contract_partners(_))]
        negotiated = [_ for _ in world.saved_contracts if all(not is_system_agent(a) for a in _contract_partners(_))]
        n_exogenous = len(exogenous)
        n_negotiated = len(negotiated)
        n_exogenous_signed = len([_ for _ in exogenous if _["signed_at"] >= 0])
        n_negotiated_signed = len([_ for _ in negotiated if _["signed_at"] >= 0])
        print_and_log(
            f"Exogenous Contracts : {n_exogenous} of which {n_exogenous_signed} "
            f" were signed ({n_exogenous_signed / n_exogenous if n_exogenous != 0 else 0: 0.1%})"
        )
        print_and_log(
            f"Negotiated Contracts: {n_negotiated} of which {n_negotiated_signed} "
            f" were signed ({n_negotiated_signed / n_negotiated if n_negotiated != 0 else 0: 0.1%})"
        )
        print_and_log(
            f"All Contracts       : {n_exogenous + n_negotiated} of which {n_exogenous_signed + n_negotiated_signed} "
            f" were signed ({1 - world.cancellation_rate:0.1%})"
        )
        print_and_log(
            f"Executed: {world.contract_execution_fraction:0.1%}"
            f", Breached: {world.breach_fraction:0.1%}"
            f", Erred: {world.contract_err_fraction:0.1%}"
            f", Nullified: {world.contract_nullification_fraction:0.1%}"
            f", Dropped: {world.contract_dropping_fraction:0.1%}"
            f" (Sum:{total: 0.0%})\n"
            f"Negotiated: {n_negs} Concluded: {n_contracts} Signed: {n_signed} Dropped: {n_dropped}  "
            f"Nullified: {n_nullified} "
            f"Erred {n_erred} Breached {n_breached} (b. level {world.breach_level:0.1%}) => Executed: {n_executed}\n"
            f"Business size: "
            f"{world.business_size}\n"
            f"Welfare: {world.welfare(True)} ({world.relative_welfare(True):5.03%})\n"
            f"Winners: {winners}\n"
            f"Running Time {humanize_time(elapsed)}"
        )
    else:
        print_and_log("No contracts! :-(")
        print_and_log(f"Running Time {humanize_time(elapsed)}")

    if failed and exception:
        print(exception)
        world.logdebug(exception)
        print(f"FAILED at step {world.current_step} of {world.n_steps}\n")
    else:
        save_run_info(world.name, log_dir, "world")


def _run_anac_world_options(f):
    decorators = [
        click.option("--steps", default=10, type=int, help="Number of steps."),
        click.option(
            "--competitors",
            default=None,
            help="A semicolon (;) separated list of agent types to use for the simulation.",
        ),
        click.option(
            "--log",
            type=click.Path(file_okay=False, dir_okay=True),
            default=default_world_path(),
            help="Default location to save logs (A folder will be created under it)",
        ),
        click.option("--time", "-t", default=-1, type=int, help="Allowed time for the simulation"),
        click.option(
            "--log-ufuns/--no-ufun-logs",
            default=False,
            help="Log ufuns into their own CSV file. Only effective if --debug is given",
        ),
        click.option(
            "--log-negs/--no-neg-logs",
            default=True,
            help="Log all negotiations. Only effective if --debug is given",
        ),
        click.option(
            "--compact/--debug",
            default=False,
            help="If True, effort is exerted to reduce the memory footprint whichincludes reducing logs dramatically.",
        ),
        click.option(
            "--show-contracts/--no-contracts",
            default=False,
            help="Show or do not show all signed contracts",
        ),
        click.option(
            "--raise-exceptions/--ignore-exceptions",
            default=True,
            help="Whether to ignore agent exceptions",
        ),
        click.option(
            "--oneshot/--std",
            default=False,
            help="Whether to run a one-shot game or a standard game",
        ),
        click.option(
            "--path",
            default="",
            help="A path to be added to PYTHONPATH in which all competitors are stored. You can path a : separated list of "
            "paths on linux/mac and a ; separated list in windows",
        ),
        click.option(
            "--name",
            default="",
            help="World name. Used as the folder name in which it will be saved",
        ),
        click.option(
            "--world-config",
            type=click.Path(dir_okay=False, file_okay=True),
            default=None,
            multiple=False,
            help="A file to load extra configuration parameters for world simulations from.",
        ),
        click.option(
            "--method",
            type=click.Choice(["guaranteed_profit", "profitable"]),
            default="profitable",
            help="The method used for world generation",
        ),
        click_config_file.configuration_option(),
        click.option(
            "--reveal-names/--hide-names",
            default=None,
            help="Show agent types in agent names (e.g. 02Gr@0, for debugging) or hide them (e.g. 02@0). "
            "Default: hidden from 2027 (as in the official competition), shown for earlier years.",
        ),
    ]
    for decorator in reversed(decorators):
        f = decorator(f)
    return f


def _run_anac_world(
    year,
    steps,
    time,
    competitors,
    log,
    compact,
    log_ufuns,
    log_negs,
    raise_exceptions,
    path,
    world_config,
    show_contracts,
    oneshot,
    name,
    method,
    reveal_names=None,
):
    if reveal_names is None:
        reveal_names = _reveal_names_by_default(year)
    if not competitors:
        competitors = (
            (DEFAULT_ONESHOT + ";" + ";".join(DEFAULT_ONESHOT_NONCOMPETITORS))
            if oneshot
            else (DEFAULT_STD + ";" + ";".join(DEFAULT_STD_NONCOMPETITORS))
        )
    world_type = {
        2024: (SCML2024OneShotWorld, SCML2024StdWorld),
        2025: (SCML2025OneShotWorld, SCML2025StdWorld),
        2026: (SCML2026OneShotWorld, SCML2026StdWorld),
        2027: (SCML2027OneShotWorld, SCML2027StdWorld),
    }[year][0 if oneshot else 1]
    if time <= 0:
        time = None
    kwargs = {"n_steps": steps}
    if world_config is not None and len(world_config) > 0:
        for wc in world_config:
            kwargs.update(load(wc))
    if len(path) > 0:
        sys.path.append(path)

    params = kwargs

    if compact:
        log_ufuns = False
        log_negs = False

    log_dir = _path(log)

    world_name = name if name else unique_name(base=f"scml{year}{'oneshot' if oneshot else 'std'}", add_time=True, rand_digits=0)
    log_dir = log_dir / world_name
    log_dir = log_dir.absolute()
    os.makedirs(log_dir, exist_ok=True)

    exception = None

    def _no_default(s):
        return (not oneshot and not (s.startswith("scml.std.agents."))) or (oneshot and not (s.startswith("scml.oneshot.agents.")))

    all_competitors = competitors.split(";")
    for i, cp in enumerate(all_competitors):
        if "." not in cp:
            if oneshot:
                all_competitors[i] = "scml.oneshot.agents." + cp
            else:
                all_competitors[i] = "scml.std.agents." + cp
    all_competitors_params = [{} for _ in all_competitors]
    kwargs.update(
        {
            "time_limit": time,
            "compact": compact,
            "log_ufuns": log_ufuns,
            "agent_types": all_competitors,
            "agent_params": all_competitors_params,
            "log_negotiations": log_negs,
            "log_folder": log_dir,
            "name": world_name,
            "ignore_agent_exceptions": not raise_exceptions,
            "ignore_contract_execution_exceptions": not raise_exceptions,
            "ignore_simulation_exceptions": not raise_exceptions,
            "ignore_negotiation_exceptions": not raise_exceptions,
            "exogenous_generation_method": method,
        }
    )
    if oneshot:
        kwargs.update({"storage_cost": 0, "storage_cost_dev": 0, "perishable": True})
    else:
        kwargs.update({"disposal_cost": 0, "disposal_cost_dev": 0, "perishable": False})
    world = world_type(**world_type.generate(**kwargs), agent_name_reveals_type=reveal_names)
    failed = False
    strt = perf_counter()
    try:
        for _ in track(range(world.n_steps), total=world.n_steps):
            elapsed = perf_counter() - strt
            if world.time_limit is not None and elapsed >= world.time_limit:
                break
            if not world.step():
                break
    except Exception:
        exception = traceback.format_exc()
        failed = True
    elapsed = perf_counter() - strt

    def print_and_log(s):
        world.logdebug(s)
        print(s)

    world.logdebug(f"{pformat(world.stats, compact=True)}")
    world.logdebug(
        f"=================================================\n"
        f"steps: {steps}, time: {time}\n"
        f"=================================================="
    )

    save_stats(world=world, log_dir=log_dir, params=params)

    if len(world.saved_contracts) > 0:
        data = pd.DataFrame(world.saved_contracts)
        data = data.sort_values(["delivery_time"])
        data = data.loc[
            data.signed_at >= 0,
            [
                "seller_name",
                "buyer_name",
                "delivery_time",
                "unit_price",
                "quantity",
                "product_name",
                "n_neg_steps",
                "signed_at",
                "executed_at",
            ],
        ]
        data.columns = [
            "seller",
            "buyer",
            "t",
            "price",
            "q",
            "product",
            "steps",
            "signed",
            "executed",
        ]
        data["executed"] = data["signed"] = data["t"]
        if show_contracts:
            print_and_log(tabulate(data, headers="keys", tablefmt="psql"))

        d2 = (
            data.loc[(~(data["executed"].isnull())) & (data["executed"] > -1), :]
            .groupby(["product"])
            .apply(
                lambda x: pd.DataFrame(
                    [
                        {
                            "uprice": np.sum(x["price"] * x["q"]) / np.sum(x["q"]),
                            "quantity": np.sum(x["q"]),
                        }
                    ]
                )
            )
        )
        d2 = d2.reset_index().sort_values(["product"])
        d2["Catalog"] = world.catalog_prices[d2["product"].str.slice(start=-1).astype(int).values]
        d2["Trading"] = world.trading_prices[d2["product"].str.slice(start=-1).astype(int).values]
        d2["Product"] = d2["product"]
        d2 = d2.loc[:, ["Product", "quantity", "uprice", "Catalog", "Trading"]]

        d2.columns = ["Product", "Quantity", "Avg. Price", "Catalog", "Trading"]
        print_and_log(tabulate(d2, headers="keys", tablefmt="psql"))

        n_executed = sum(world.stats["n_contracts_executed"])
        n_negs = sum(world.stats["n_negotiations"])
        n_contracts = len(world.saved_contracts)
        try:
            agent_scores = sorted(
                ([_.name, world.scores()[_.id]] for _ in world.agents.values() if not is_system_agent(_.id)),
                key=lambda x: x[1],
                reverse=True,
            )
            agent_scores = pd.DataFrame(data=np.array(agent_scores), columns=["Agent", "Final Balance"])
            print_and_log(tabulate(agent_scores, headers="keys", tablefmt="psql"))
        except Exception:
            pass
        winners = [f"{_.name} gaining {world.scores()[_.id]}" for _ in world.winners]
        print_and_log(
            f"{n_contracts} contracts :-) [N. Negotiations: {n_negs}, Agreement Rate: "
            f"{world.agreement_fraction:0.0%}]"
            f" (rounds/successful negotiation: {world.n_negotiation_rounds_successful:5.2f}, "
            f"rounds/broken negotiation: {world.n_negotiation_rounds_failed:5.2f})"
        )
        total = (
            world.contract_dropping_fraction
            + world.contract_nullification_fraction
            + world.contract_err_fraction
            + world.breach_fraction
            + world.contract_execution_fraction
        )
        n_cancelled = int(round(n_contracts * world.cancellation_rate)) if n_negs > 0 else 0
        n_signed = n_contracts - n_cancelled
        n_dropped = int(round(n_signed * world.contract_dropping_fraction))
        n_nullified = int(round(n_signed * world.contract_nullification_fraction))
        n_erred = int(round(n_signed * world.contract_err_fraction))
        n_breached = int(round(n_signed * world.breach_fraction))
        n_executed = int(round(n_signed * world.contract_execution_fraction))
        exogenous = [_ for _ in world.saved_contracts if any(is_system_agent(a) for a in _["partners"])]
        negotiated = [_ for _ in world.saved_contracts if all(not is_system_agent(a) for a in _["partners"])]
        n_exogenous = len(exogenous)
        n_negotiated = len(negotiated)
        n_exogenous_signed = len([_ for _ in exogenous if _["signed_at"] >= 0])
        n_negotiated_signed = len([_ for _ in negotiated if _["signed_at"] >= 0])
        print_and_log(
            f"Exogenous Contracts : {n_exogenous} of which {n_exogenous_signed} "
            f" were signed ({n_exogenous_signed / n_exogenous if n_exogenous != 0 else 0: 0.1%})"
        )
        print_and_log(
            f"Negotiated Contracts: {n_negotiated} of which {n_negotiated_signed} "
            f" were signed ({n_negotiated_signed / n_negotiated if n_negotiated != 0 else 0: 0.1%})"
        )
        print_and_log(
            f"All Contracts       : {n_exogenous + n_negotiated} of which {n_exogenous_signed + n_negotiated_signed} "
            f" were signed ({1 - world.cancellation_rate:0.1%})"
        )
        print_and_log(
            f"Executed: {world.contract_execution_fraction:0.1%}"
            f", Breached: {world.breach_fraction:0.1%}"
            f", Erred: {world.contract_err_fraction:0.1%}"
            f", Nullified: {world.contract_nullification_fraction:0.1%}"
            f", Dropped: {world.contract_dropping_fraction:0.1%}"
            f" (Sum:{total: 0.0%})\n"
            f"Negotiated: {n_negs} Concluded: {n_contracts} Signed: {n_signed} Dropped: {n_dropped}  "
            f"Nullified: {n_nullified} "
            f"Erred {n_erred} Breached {n_breached} (b. level {world.breach_level:0.1%}) => Executed: {n_executed}\n"
            f"Business size: "
            f"{world.business_size}\n"
            f"Welfare: {world.welfare(True)} ({world.relative_welfare(True):5.03%})\n"
            f"Winners: {winners}\n"
            f"Running Time {humanize_time(elapsed)}"
        )
    else:
        print_and_log("No contracts! :-(")
        print_and_log(f"Running Time {humanize_time(elapsed)}")

    if failed and exception:
        print(exception)
        world.logdebug(exception)
        print(f"FAILED at step {world.current_step} of {world.n_steps}\n")
    else:
        save_run_info(world.name, log_dir, "world")


@main.command(help="Run an SCML 2024 world simulation")  # type: ignore
@_run_anac_world_options
def run2024(**kwargs):
    _run_anac_world(2024, **kwargs)


@main.command(help="Run an SCML 2025 world simulation (same rules as 2024)")  # type: ignore
@_run_anac_world_options
def run2025(**kwargs):
    _run_anac_world(2025, **kwargs)


@main.command(help="Run an SCML 2026 world simulation (same rules as 2025)")  # type: ignore
@_run_anac_world_options
def run2026(**kwargs):
    _run_anac_world(2026, **kwargs)


@main.command(help="Run an SCML 2027 world simulation (same rules as 2026)")  # type: ignore
@_run_anac_world_options
def run2027(**kwargs):
    _run_anac_world(2027, **kwargs)


@main.command(help="Runs an SCML2019 tournament")  # type: ignore
@click.option(
    "--parallel/--serial",
    default=True,
    help="Run a parallel/serial tournament on a single machine",
)
@click.option(
    "--name",
    "-n",
    default="random",
    help='The name of the tournament. The special value "random" will result in a random name',
)
@click.option(
    "--steps",
    "-s",
    default=10,
    type=int,
    help="Number of steps. If passed then --steps-min and --steps-max are ignored",
)
@click.option(
    "--ttype",
    "--tournament-type",
    "--tournament",
    default="std",
    type=click.Choice(["collusion", "std", "sabotage"]),
    help="The config to use. It can be collusion, std or sabotage",
)
@click.option(
    "--timeout",
    "-t",
    default=-1,
    type=int,
    help="Timeout the whole tournament after the given number of seconds (0 for infinite)",
)
@click.option(
    "--configs",
    default=5,
    type=int,
    help="Number of unique configurations to generate.",
)
@click.option("--runs", default=2, help="Number of runs for each configuration")
@click.option(
    "--max-runs",
    default=-1,
    type=int,
    help="Maximum total number of runs. Zero or negative numbers mean no limit",
)
@click.option(
    "--competitors",
    default="GreedyFactoryManager;DoNothingFactoryManager",
    help="A semicolon (;) separated list of agent types to use for the competition. You"
    " can also pass the special value default for the default builtin"
    " agents",
)
@click.option(
    "--non-competitors",
    default="",
    help="A semicolon (;) separated list of agent types to exist in the worlds as non-competitors (their scores will not be calculated).",
)
@click.option(
    "--log",
    "-l",
    type=click.Path(dir_okay=True, file_okay=False),
    default=default_tournament_path(),
    help="Default location to save logs (A folder will be created under it)",
)
@click.option(
    "--world-config",
    type=click.Path(dir_okay=False, file_okay=True),
    default=None,
    multiple=False,
    help="A file to load extra configuration parameters for world simulations from.",
)
@click.option(
    "--verbosity",
    default=1,
    type=int,
    help="verbosity level (from 0 == silent to 1 == world progress)",
)
@click.option(
    "--log-ufuns/--no-ufun-logs",
    default=False,
    help="Log ufuns into their own CSV file. Only effective if --debug is given",
)
@click.option(
    "--log-negs/--no-neg-logs",
    default=True,
    help="Log all negotiations. Only effective if --debug is given",
)
@click.option(
    "--compact/--debug",
    default=True,
    help="If True, effort is exerted to reduce the memory footprint whichincludes reducing logs dramatically.",
)
@click.option(
    "--raise-exceptions/--ignore-exceptions",
    default=True,
    help="Whether to ignore agent exceptions",
)
@click.option(
    "--path",
    default="",
    help="A path to be added to PYTHONPATH in which all competitors are stored. You can path a : separated list of "
    "paths on linux/mac and a ; separated list in windows",
)
@click.option(
    "--output",
    default="",
    type=str,
    help="A file to save the final results to",
)
@click.option(
    "--cw",
    default=3,
    type=int,
    help="Number of competitors to run at every world simulation. It must "
    "either be left at default or be a number > 1 and < the number "
    "of competitors passed using --competitors",
)
@click_config_file.configuration_option()
def tournament2019(
    output,
    parallel,
    name,
    steps,
    ttype,
    timeout,
    configs,
    runs,
    max_runs,
    competitors,
    non_competitors,
    log,
    world_config,
    verbosity,
    log_ufuns,
    log_negs,
    compact,
    raise_exceptions,
    path,
    cw,
):
    if len(output) == 0 or output == "none":
        output = None
    if output:
        output = Path(output).absolute()
        parent = output.parent
        parent.mkdir(exist_ok=True, parents=True)

    kwargs = {}
    if world_config is not None and len(world_config) > 0:
        for wc in world_config:
            kwargs.update(load(wc))
    log = _path(log)
    if len(path) > 0:
        sys.path.append(path)
    warning_n_runs = 2000
    if timeout <= 0:
        timeout = None
    if name == "random":
        name = unique_name(base="", rand_digits=0)
    if max_runs <= 0:
        max_runs = None
    if compact:
        log_ufuns = False

    reveal_names = True
    if not compact:
        verbosity = max(1, verbosity)

    worlds_per_config = None if max_runs is None else int(round(max_runs / (configs * runs)))

    all_competitors = competitors.split(";")
    for i, cp in enumerate(all_competitors):
        if "." not in cp:
            all_competitors[i] = ("scml.scml2019.factory_managers.builtins.") + cp
    all_competitors_params = [{} for _ in range(len(all_competitors))]

    permutation_size = len(all_competitors) if "sabotage" not in ttype else 1
    if cw > len(all_competitors):
        cw = len(all_competitors)
    recommended = runs * configs * permutation_size
    if worlds_per_config is not None and worlds_per_config < 1:
        print(
            f"You need at least {(configs * runs)} runs even with a single permutation of managers."
            f".\n\nSet --max-runs to at least {(configs * runs)} (Recommended {recommended})"
        )
        return

    if max_runs is not None and max_runs < recommended:
        print(f"You are running {max_runs} worlds only but it is recommended to set {max_runs} to at least {recommended}. Will continue")

    if ttype == "std":
        pass

    if worlds_per_config is None:
        n_worlds = permutation_size * runs * configs * (nCr(len(all_competitors), cw) if "sabotage" not in ttype else 1)
        if n_worlds > warning_n_runs:
            print(
                f"You are running the maximum possible number of permutations for each configuration. This is roughly"
                f" {n_worlds} simulations (each for {steps} steps). That will take a VERY long time."
                f"\n\nYou can reduce the number of simulations by setting --configs>=1 (currently {configs}) or "
                f"--runs>= 1 (currently {runs}) to a lower value. "
                f"\nFinally, you can limit the maximum number of worlds to run by setting --max-runs=integer."
            )
            max_runs = int(
                input(
                    f"Input the maximum number of simulations to run. Zero to run all of the {n_worlds} "
                    f"simulations. ^C or a negative number to exit [0 : {n_worlds}]:"
                )
            )
            if max_runs == 0:
                max_runs = None
            if max_runs is not None and max_runs < 0:
                exit(0)
            worlds_per_config = None if max_runs is None else int(round(max_runs / (configs * runs)))

    parallelism = "parallel" if parallel else "serial"

    non_competitor_params = None
    if len(non_competitors) < 1:
        non_competitors = None
    else:
        non_competitors = non_competitors.split(";")
        for i, cp in enumerate(non_competitors):
            if "." not in cp:
                non_competitors[i] = (
                    "scml.scml2019.factory_managers.builtins."
                    # if "2019" in ttype
                    # else "scml.scml2020.agents."
                ) + cp
    if non_competitors is None:
        non_competitors = (DefaultGreedyManager,)
        non_competitor_params = ({},)
    print(f"Tournament will be run between {len(all_competitors)} agents: ")
    pprint(all_competitors)
    print("Non-competitors are: ")
    pprint(non_competitors)
    runner = anac2019_std if ttype == "std" else anac2019_collusion if ttype == "collusion" else anac2019_sabotage
    kwargs["round_robin"] = True
    start = perf_counter()
    results = runner(
        competitors=all_competitors,
        competitor_params=all_competitors_params,
        non_competitors=non_competitors,
        non_competitor_params=non_competitor_params,  # type: ignore
        agent_names_reveal_type=reveal_names,
        n_competitors_per_world=cw,
        n_configs=configs,
        n_runs_per_world=runs,
        parallelism=parallelism,
        max_worlds_per_config=worlds_per_config,
        tournament_path=str(log) if log else log,
        total_timeout=timeout,
        name=name,
        verbose=verbosity > 0,
        compact=compact,
        n_steps=steps,
        log_ufuns=log_ufuns,
        log_negotiations=log_negs,
        ignore_agent_exceptions=not raise_exceptions,
        ignore_contract_execution_exceptions=not raise_exceptions,
        ignore_simulation_exceptions=not raise_exceptions,
        ignore_negotiation_exceptions=not raise_exceptions,
        **kwargs,  # type: ignore
    )
    end_time = humanize_time(perf_counter() - start)
    display_results(results, "median", output)
    print(f"Finished in {end_time}")


@main.command(help="Runs an SCML2020 tournament")  # type: ignore
@click.option(
    "--name",
    "-n",
    default="random",
    help='The name of the tournament. The special value "random" will result in a random name',
)
@click.option(
    "--steps",
    "-s",
    default=10,
    type=int,
    help="Number of steps. If passed then --steps-min and --steps-max are ignored",
)
@click.option(
    "--ttype",
    "--tournament-type",
    "--tournament",
    default="std",
    type=click.Choice(["collusion", "std"]),
    help="The config to use. It can be collusion or std",
)
@click.option(
    "--timeout",
    "-t",
    default=-1,
    type=int,
    help="Timeout the whole tournament after the given number of seconds (0 for infinite)",
)
@click.option(
    "--configs",
    default=5,
    type=int,
    help="Number of unique configurations to generate.",
)
@click.option("--runs", default=2, help="Number of runs for each configuration")
@click.option(
    "--max-runs",
    default=-1,
    type=int,
    help="Maximum total number of runs. Zero or negative numbers mean no limit",
)
@click.option(
    "--competitors",
    default=DEFAULT_STD_OLD,
    help="A semicolon (;) separated list of agent types to use for the competition. You"
    " can also pass the special value default for the default builtin"
    " agents",
)
@click.option(
    "--non-competitors",
    default=";".join(DEFAULT_STD_NONCOMPETITORS_OLD),
    help="A semicolon (;) separated list of agent types to exist in the worlds as non-competitors (their scores will not be calculated).",
)
@click.option(
    "--log",
    "-l",
    type=click.Path(dir_okay=True, file_okay=False),
    default=default_tournament_path(),
    help="Default location to save logs (A folder will be created under it)",
)
@click.option(
    "--world-config",
    type=click.Path(dir_okay=False, file_okay=True),
    default=None,
    multiple=False,
    help="A file to load extra configuration parameters for world simulations from.",
)
@click.option(
    "--verbosity",
    default=1,
    type=int,
    help="verbosity level (from 0 == silent to 1 == world progress)",
)
@click.option(
    "--log-ufuns/--no-ufun-logs",
    default=False,
    help="Log ufuns into their own CSV file. Only effective if --debug is given",
)
@click.option(
    "--log-negs/--no-neg-logs",
    default=True,
    help="Log all negotiations. Only effective if --debug is given",
)
@click.option(
    "--compact/--debug",
    default=True,
    help="If True, effort is exerted to reduce the memory footprint whichincludes reducing logs dramatically.",
)
@click.option(
    "--raise-exceptions/--ignore-exceptions",
    default=True,
    help="Whether to ignore agent exceptions",
)
@click.option(
    "--path",
    default="",
    help="A path to be added to PYTHONPATH in which all competitors are stored. You can path a : separated list of "
    "paths on linux/mac and a ; separated list in windows",
)
@click.option(
    "--cw",
    default=3,
    type=int,
    help="Number of competitors to run at every world simulation. It must "
    "either be left at default or be a number > 1 and < the number "
    "of competitors passed using --competitors",
)
@click.option(
    "--parallel/--serial",
    default=True,
    help="Run a parallel/serial tournament on a single machine",
)
@click.option(
    "--output",
    default="",
    type=str,
    help="A file to save the final results to",
)
@click_config_file.configuration_option()
def tournament2020(
    name,
    steps,
    timeout,
    ttype,
    log,
    verbosity,
    runs,
    configs,
    max_runs,
    competitors,
    world_config,
    non_competitors,
    compact,
    log_ufuns,
    log_negs,
    raise_exceptions,
    path,
    cw,
    parallel,
    output,
):
    if len(output) == 0 or output == "none":
        output = None
    if output:
        output = Path(output).absolute()
        parent = output.parent
        parent.mkdir(exist_ok=True, parents=True)

    kwargs = {}
    if world_config is not None and len(world_config) > 0:
        for wc in world_config:
            kwargs.update(load(wc))
    log = _path(log)
    if len(path) > 0:
        sys.path.append(path)
    warning_n_runs = 2000
    if timeout <= 0:
        timeout = None
    if name == "random":
        name = unique_name(base="", rand_digits=0)
    if max_runs <= 0:
        max_runs = None
    if compact:
        log_ufuns = False

    reveal_names = True
    if not compact:
        verbosity = max(1, verbosity)

    worlds_per_config = None if max_runs is None else int(round(max_runs / (configs * runs)))

    all_competitors = competitors.split(";")
    for i, cp in enumerate(all_competitors):
        if "." not in cp:
            all_competitors[i] = ("scml.scml2020.agents.") + cp
    all_competitors_params = [{} for _ in range(len(all_competitors))]

    permutation_size = len(all_competitors)
    if cw > len(all_competitors):
        cw = len(all_competitors)
    recommended = runs * configs * permutation_size
    if worlds_per_config is not None and worlds_per_config < 1:
        print(
            f"You need at least {(configs * runs)} runs even with a single permutation of managers."
            f".\n\nSet --max-runs to at least {(configs * runs)} (Recommended {recommended})"
        )
        return

    if max_runs is not None and max_runs < recommended:
        print(f"You are running {max_runs} worlds only but it is recommended to set {max_runs} to at least {recommended}. Will continue")

    if ttype == "std":
        pass

    if worlds_per_config is None:
        n_worlds = permutation_size * runs * configs * nCr(len(all_competitors), cw)
        if n_worlds > warning_n_runs:
            print(
                f"You are running the maximum possible number of permutations for each configuration. This is roughly"
                f" {n_worlds} simulations (each for {steps} steps). That will take a VERY long time."
                f"\n\nYou can reduce the number of simulations by setting --configs>=1 (currently {configs}) or "
                f"--runs>= 1 (currently {runs}) to a lower value. "
                f"\nFinally, you can limit the maximum number of worlds to run by setting --max-runs=integer."
            )
            max_runs = int(
                input(
                    f"Input the maximum number of simulations to run. Zero to run all of the {n_worlds} "
                    f"simulations. ^C or a negative number to exit [0 : {n_worlds}]:"
                )
            )
            if max_runs == 0:
                max_runs = None
            if max_runs is not None and max_runs < 0:
                exit(0)
            worlds_per_config = None if max_runs is None else int(round(max_runs / (configs * runs)))

    non_competitor_params = None
    if len(non_competitors) < 1:
        non_competitors = None
    else:
        non_competitors = non_competitors.split(";")
        for i, cp in enumerate(non_competitors):
            if "." not in cp:
                non_competitors[i] = ("scml.scml2020.agents.") + cp

    if non_competitors is None:
        non_competitors = DefaultAgents
        non_competitor_params = tuple({} for _ in range(len(non_competitors)))
    print(f"Tournament will be run between {len(all_competitors)} agents: ")
    pprint(all_competitors)
    print("Non-competitors are: ")
    pprint(non_competitors)
    runner = anac2020_std if ttype == "std" else anac2020_collusion
    parallelism = "parallel" if parallel else "serial"
    prog_callback = print_world_progress if verbosity > 1 else None
    start = perf_counter()
    kwargs["round_robin"] = True
    results = runner(
        competitors=all_competitors,
        competitor_params=all_competitors_params,
        non_competitors=non_competitors,
        non_competitor_params=non_competitor_params,
        agent_names_reveal_type=reveal_names,
        n_competitors_per_world=cw,
        n_configs=configs,
        n_runs_per_world=runs,
        max_worlds_per_config=worlds_per_config,
        tournament_path=log,
        total_timeout=timeout,
        name=name,
        verbose=verbosity > 0,
        compact=compact,
        n_steps=steps,
        parallelism=parallelism,
        world_progress_callback=prog_callback,
        log_ufuns=log_ufuns,
        log_negotiations=log_negs,
        ignore_agent_exceptions=not raise_exceptions,
        ignore_contract_execution_exceptions=not raise_exceptions,
        ignore_simulation_exceptions=not raise_exceptions,
        ignore_negotiation_exceptions=not raise_exceptions,
        **kwargs,  # type: ignore
    )
    end_time = humanize_time(perf_counter() - start)
    display_results(results, "median", output)
    print(f"Finished in {end_time}")
    assert isinstance(results, TournamentResults)
    save_run_info(name, results.path, "tournament")


@main.command(help="Runs an SCML2021 tournament")  # type: ignore
@click.option(
    "--name",
    "-n",
    default="random",
    help='The name of the tournament. The special value "random" will result in a random name',
)
@click.option(
    "--steps",
    "-s",
    default=10,
    type=int,
    help="Number of steps. If passed then --steps-min and --steps-max are ignored",
)
@click.option(
    "--ttype",
    "--tournament-type",
    "--tournament",
    default="std",
    type=click.Choice(["collusion", "std", "oneshot"]),
    help="The config to use. It can be collusion, std, or oneshot",
)
@click.option(
    "--timeout",
    "-t",
    default=-1,
    type=int,
    help="Timeout the whole tournament after the given number of seconds (0 for infinite)",
)
@click.option(
    "--configs",
    default=5,
    type=int,
    help="Number of unique configurations to generate.",
)
@click.option("--runs", default=2, help="Number of runs for each configuration")
@click.option(
    "--max-runs",
    default=-1,
    type=int,
    help="Maximum total number of runs. Zero or negative numbers mean no limit",
)
@click.option(
    "--competitors",
    default=None,
    help="A semicolon (;) separated list of agent types to use for the competition. You"
    " can also pass the special value default for the default builtin"
    " agents",
)
@click.option(
    "--non-competitors",
    default="",
    help="A semicolon (;) separated list of agent types to exist in the worlds as non-competitors (their scores will not be calculated).",
)
@click.option(
    "--log",
    "-l",
    type=click.Path(dir_okay=True, file_okay=False),
    default=default_tournament_path(),
    help="Default location to save logs (A folder will be created under it)",
)
@click.option(
    "--world-config",
    type=click.Path(dir_okay=False, file_okay=True),
    default=None,
    multiple=False,
    help="A file to load extra configuration parameters for world simulations from.",
)
@click.option(
    "--verbosity",
    default=1,
    type=int,
    help="verbosity level (from 0 == silent to 1 == world progress)",
)
@click.option(
    "--log-ufuns/--no-ufun-logs",
    default=False,
    help="Log ufuns into their own CSV file. Only effective if --debug is given",
)
@click.option(
    "--log-negs/--no-neg-logs",
    default=True,
    help="Log all negotiations. Only effective if --debug is given",
)
@click.option(
    "--compact/--debug",
    default=True,
    help="If True, effort is exerted to reduce the memory footprint whichincludes reducing logs dramatically.",
)
@click.option(
    "--raise-exceptions/--ignore-exceptions",
    default=True,
    help="Whether to ignore agent exceptions",
)
@click.option(
    "--path",
    default="",
    help="A path to be added to PYTHONPATH in which all competitors are stored. You can path a : separated list of "
    "paths on linux/mac and a ; separated list in windows",
)
@click.option(
    "--cw",
    default=1,
    type=int,
    help="Number of competitors to run at every world simulation. It must "
    "either be left at default or be a number > 1 and < the number "
    "of competitors passed using --competitors",
)
@click.option(
    "--parallel/--serial",
    default=True,
    help="Run a parallel/serial tournament on a single machine",
)
@click.option(
    "--output",
    default="",
    type=str,
    help="A file to save the final results to",
)
@click_config_file.configuration_option()
def tournament2021(
    name,
    steps,
    timeout,
    ttype,
    log,
    verbosity,
    runs,
    configs,
    max_runs,
    competitors,
    world_config,
    non_competitors,
    compact,
    log_ufuns,
    log_negs,
    raise_exceptions,
    path,
    cw,
    parallel,
    output,
):
    oneshot = ttype == "oneshot"
    if not competitors:
        competitors = DEFAULT_ONESHOT if oneshot else DEFAULT_STD_OLD
    if not non_competitors:
        non_competitors = _default_noncompetitor_names(2021, True) if oneshot else ";".join(DEFAULT_STD_NONCOMPETITORS_OLD)
    if len(output) == 0 or output == "none":
        output = None
    if output:
        output = Path(output).absolute()
        parent = output.parent
        parent.mkdir(exist_ok=True, parents=True)

    kwargs = {}
    if world_config is not None and len(world_config) > 0:
        for wc in world_config:
            kwargs.update(load(wc))
    log = _path(log)
    if len(path) > 0:
        sys.path.append(path)
    warning_n_runs = 2000
    if timeout <= 0:
        timeout = None
    if name == "random":
        name = unique_name(base="", rand_digits=0)
    if max_runs <= 0:
        max_runs = None
    if compact:
        log_ufuns = False

    reveal_names = True
    if not compact:
        verbosity = max(1, verbosity)

    worlds_per_config = None if max_runs is None else int(round(max_runs / (configs * runs)))

    all_competitors = competitors.split(";")
    for i, cp in enumerate(all_competitors):
        if "." not in cp:
            if oneshot:
                all_competitors[i] = ("scml.oneshot.agents.") + cp
            else:
                all_competitors[i] = ("scml.scml2020.agents.") + cp
    all_competitors_params = [{} for _ in range(len(all_competitors))]

    permutation_size = len(all_competitors)
    if cw > len(all_competitors):
        cw = len(all_competitors)
    recommended = runs * configs * permutation_size
    if worlds_per_config is not None and worlds_per_config < 1:
        print(
            f"You need at least {(configs * runs)} runs even with a single permutation of managers."
            f".\n\nSet --max-runs to at least {(configs * runs)} (Recommended {recommended})"
        )
        return

    if max_runs is not None and max_runs < recommended:
        print(f"You are running {max_runs} worlds only but it is recommended to set {max_runs} to at least {recommended}. Will continue")

    if ttype == "std":
        pass

    if worlds_per_config is None:
        n_worlds = permutation_size * runs * configs * nCr(len(all_competitors), cw)
        if n_worlds > warning_n_runs:
            print(
                f"You are running the maximum possible number of permutations for each configuration. This is roughly"
                f" {n_worlds} simulations (each for {steps} steps). That will take a VERY long time."
                f"\n\nYou can reduce the number of simulations by setting --configs>=1 (currently {configs}) or "
                f"--runs>= 1 (currently {runs}) to a lower value. "
                f"\nFinally, you can limit the maximum number of worlds to run by setting --max-runs=integer."
            )
            max_runs = int(
                input(
                    f"Input the maximum number of simulations to run. Zero to run all of the {n_worlds} "
                    f"simulations. ^C or a negative number to exit [0 : {n_worlds}]:"
                )
            )
            if max_runs == 0:
                max_runs = None
            if max_runs is not None and max_runs < 0:
                exit(0)
            worlds_per_config = None if max_runs is None else int(round(max_runs / (configs * runs)))

    non_competitor_params = None
    if len(non_competitors) < 1:
        non_competitors = None
    else:
        non_competitors = non_competitors.split(";")
        for i, cp in enumerate(non_competitors):
            if "." not in cp:
                if oneshot:
                    non_competitors[i] = ("scml.oneshot.agents.") + cp
                else:
                    non_competitors[i] = ("scml.scml2020.agents.") + cp

    if non_competitors is None:
        non_competitors = default_non_competitors(2021, True) if ttype == "oneshot" else DEFAULT_2021_NONCOMPETITORS
        non_competitor_params = tuple({} for _ in range(len(non_competitors)))
    print(f"Tournament will be run between {len(all_competitors)} agents: ")
    pprint(all_competitors)
    print("Non-competitors are: ")
    pprint(non_competitors)
    runner = anac2021_std if ttype == "std" else anac2021_collusion if ttype == "collusion" else anac2021_oneshot
    parallelism = "parallel" if parallel else "serial"
    prog_callback = print_world_progress if verbosity > 1 else None
    start = perf_counter()
    kwargs["round_robin"] = True
    results = runner(
        competitors=all_competitors,
        competitor_params=all_competitors_params,
        non_competitors=non_competitors,
        non_competitor_params=non_competitor_params,
        agent_names_reveal_type=reveal_names,
        n_competitors_per_world=cw,
        n_configs=configs,
        n_runs_per_world=runs,
        max_worlds_per_config=worlds_per_config,
        tournament_path=log,
        total_timeout=timeout,
        name=name,
        verbose=verbosity > 0,
        compact=compact,
        n_steps=steps,
        parallelism=parallelism,
        world_progress_callback=prog_callback,
        log_ufuns=log_ufuns,
        log_negotiations=log_negs,
        ignore_agent_exceptions=not raise_exceptions,
        ignore_contract_execution_exceptions=not raise_exceptions,
        ignore_simulation_exceptions=not raise_exceptions,
        ignore_negotiation_exceptions=not raise_exceptions,
        **kwargs,  # type: ignore
    )
    end_time = humanize_time(perf_counter() - start)
    display_results(results, "median", output)
    print(f"Finished in {end_time}")
    assert isinstance(results, TournamentResults)
    save_run_info(name, results.path, "tournament")


@main.command(help="Runs an SCML2022 tournament")  # type: ignore
@click.option(
    "--name",
    "-n",
    default="random",
    help='The name of the tournament. The special value "random" will result in a random name',
)
@click.option(
    "--steps",
    "-s",
    default=10,
    type=int,
    help="Number of steps. If passed then --steps-min and --steps-max are ignored",
)
@click.option(
    "--ttype",
    default="std",
    type=click.Choice(["collusion", "std", "oneshot"]),
    help="The config to use. It can be collusion or std",
)
@click.option(
    "--timeout",
    "-t",
    default=-1,
    type=int,
    help="Timeout the whole tournament after the given number of seconds (0 for infinite)",
)
@click.option(
    "--configs",
    default=5,
    type=int,
    help="Number of unique configurations to generate.",
)
@click.option("--runs", default=2, help="Number of runs for each configuration")
@click.option(
    "--max-runs",
    default=-1,
    type=int,
    help="Maximum total number of runs. Zero or negative numbers mean no limit",
)
@click.option(
    "--competitors",
    default=None,
    help="A semicolon (;) separated list of agent types to use for the competition. You"
    " can also pass the special value default for the default builtin"
    " agents",
)
@click.option(
    "--non-competitors",
    default="",
    help="A semicolon (;) separated list of agent types to exist in the worlds as non-competitors (their scores will not be calculated).",
)
@click.option(
    "--log",
    "-l",
    type=click.Path(dir_okay=True, file_okay=False),
    default=default_tournament_path(),
    help="Default location to save logs (A folder will be created under it)",
)
@click.option(
    "--world-config",
    type=click.Path(dir_okay=False, file_okay=True),
    default=None,
    multiple=False,
    help="A file to load extra configuration parameters for world simulations from.",
)
@click.option(
    "--verbosity",
    default=1,
    type=int,
    help="verbosity level (from 0 == silent to 1 == world progress)",
)
@click.option(
    "--log-ufuns/--no-ufun-logs",
    default=False,
    help="Log ufuns into their own CSV file. Only effective if --debug is given",
)
@click.option(
    "--log-negs/--no-neg-logs",
    default=True,
    help="Log all negotiations. Only effective if --debug is given",
)
@click.option(
    "--compact/--debug",
    default=True,
    help="If True, effort is exerted to reduce the memory footprint whichincludes reducing logs dramatically.",
)
@click.option(
    "--raise-exceptions/--ignore-exceptions",
    default=True,
    help="Whether to ignore agent exceptions",
)
@click.option(
    "--path",
    default="",
    help="A path to be added to PYTHONPATH in which all competitors are stored. You can path a : separated list of "
    "paths on linux/mac and a ; separated list in windows",
)
@click.option(
    "--cw",
    default=3,
    type=int,
    help="Number of competitors to run at every world simulation. It must "
    "either be left at default or be a number > 1 and < the number "
    "of competitors passed using --competitors",
)
@click.option(
    "--parallel/--serial",
    default=True,
    help="Run a parallel/serial tournament on a single machine",
)
@click.option(
    "--output",
    default="",
    type=str,
    help="A file to save the final results to",
)
@click_config_file.configuration_option()
def tournament2022(
    name,
    steps,
    timeout,
    ttype,
    log,
    verbosity,
    runs,
    configs,
    max_runs,
    competitors,
    world_config,
    non_competitors,
    compact,
    log_ufuns,
    log_negs,
    raise_exceptions,
    path,
    cw,
    parallel,
    output,
):
    oneshot = ttype == "oneshot"
    if not competitors:
        competitors = DEFAULT_ONESHOT if oneshot else DEFAULT_STD_OLD
    if not non_competitors:
        non_competitors = _default_noncompetitor_names(2022, True) if oneshot else ";".join(DEFAULT_STD_NONCOMPETITORS_OLD)
    if len(output) == 0 or output == "none":
        output = None
    if output:
        output = Path(output).absolute()
        parent = output.parent
        parent.mkdir(exist_ok=True, parents=True)

    kwargs = {}
    if world_config is not None and len(world_config) > 0:
        for wc in world_config:
            kwargs.update(load(wc))
    log = _path(log)
    if len(path) > 0:
        sys.path.append(path)
    warning_n_runs = 2000
    if timeout <= 0:
        timeout = None
    if name == "random":
        name = unique_name(base="", rand_digits=0)
    if max_runs <= 0:
        max_runs = None
    if compact:
        log_ufuns = False

    reveal_names = True
    if not compact:
        verbosity = max(1, verbosity)

    worlds_per_config = None if max_runs is None else int(round(max_runs / (configs * runs)))

    all_competitors = competitors.split(";")
    for i, cp in enumerate(all_competitors):
        if "." not in cp:
            if oneshot:
                all_competitors[i] = ("scml.oneshot.agents.") + cp
            else:
                all_competitors[i] = ("scml.scml2020.agents.") + cp
    all_competitors_params = [{} for _ in range(len(all_competitors))]

    permutation_size = len(all_competitors)
    if cw > len(all_competitors):
        cw = len(all_competitors)
    recommended = runs * configs * permutation_size
    if worlds_per_config is not None and worlds_per_config < 1:
        print(
            f"You need at least {(configs * runs)} runs even with a single permutation of managers."
            f".\n\nSet --max-runs to at least {(configs * runs)} (Recommended {recommended})"
        )
        return

    if max_runs is not None and max_runs < recommended:
        print(f"You are running {max_runs} worlds only but it is recommended to set {max_runs} to at least {recommended}. Will continue")

    if worlds_per_config is None:
        n_worlds = permutation_size * runs * configs * nCr(len(all_competitors), cw)
        if n_worlds > warning_n_runs:
            print(
                f"You are running the maximum possible number of permutations for each configuration. This is roughly"
                f" {n_worlds} simulations (each for {steps} steps). That will take a VERY long time."
                f"\n\nYou can reduce the number of simulations by setting --configs>=1 (currently {configs}) or "
                f"--runs>= 1 (currently {runs}) to a lower value. "
                f"\nFinally, you can limit the maximum number of worlds to run by setting --max-runs=integer."
            )
            max_runs = int(
                input(
                    f"Input the maximum number of simulations to run. Zero to run all of the {n_worlds} "
                    f"simulations. ^C or a negative number to exit [0 : {n_worlds}]:"
                )
            )
            if max_runs == 0:
                max_runs = None
            if max_runs is not None and max_runs < 0:
                exit(0)
            worlds_per_config = None if max_runs is None else int(round(max_runs / (configs * runs)))

    non_competitor_params = None
    if len(non_competitors) < 1:
        non_competitors = None
    else:
        non_competitors = non_competitors.split(";")
        for i, cp in enumerate(non_competitors):
            if "." not in cp:
                if oneshot:
                    all_competitors[i] = ("scml.oneshot.agents.") + cp
                else:
                    all_competitors[i] = ("scml.scml2020.agents.") + cp

    if non_competitors is None:
        non_competitors = DefaultAgents2022 if ttype != "oneshot" else DefaultAgentsOneShot2022
        non_competitor_params = tuple({} for _ in range(len(non_competitors)))
    print(f"Tournament will be run between {len(all_competitors)} agents: ")
    pprint(all_competitors)
    print("Non-competitors are: ")
    pprint(non_competitors)
    runner = anac2022_std if ttype == "std" else (anac2022_oneshot if ttype == "oneshot" else anac2022_collusion)
    parallelism = "parallel" if parallel else "serial"
    prog_callback = print_world_progress if verbosity > 1 else None
    start = perf_counter()
    kwargs["round_robin"] = True
    results = runner(
        competitors=all_competitors,
        competitor_params=all_competitors_params,
        non_competitors=non_competitors,
        non_competitor_params=non_competitor_params,
        agent_names_reveal_type=reveal_names,
        n_competitors_per_world=cw,
        n_configs=configs,
        n_runs_per_world=runs,
        max_worlds_per_config=worlds_per_config,
        tournament_path=log,
        total_timeout=timeout,
        name=name,
        verbose=verbosity > 0,
        compact=compact,
        n_steps=steps,
        parallelism=parallelism,
        world_progress_callback=prog_callback,
        log_ufuns=log_ufuns,
        log_negotiations=log_negs,
        ignore_agent_exceptions=not raise_exceptions,
        ignore_contract_execution_exceptions=not raise_exceptions,
        ignore_simulation_exceptions=not raise_exceptions,
        ignore_negotiation_exceptions=not raise_exceptions,
        **kwargs,  # type: ignore
    )
    end_time = humanize_time(perf_counter() - start)
    display_results(results, "median", output)
    print(f"Finished in {end_time}")


@main.command(help="Runs an SCML2023 tournament")  # type: ignore
@click.option(
    "--name",
    "-n",
    default="random",
    help='The name of the tournament. The special value "random" will result in a random name',
)
@click.option(
    "--steps",
    "-s",
    default=10,
    type=int,
    help="Number of steps. If passed then --steps-min and --steps-max are ignored",
)
@click.option(
    "--ttype",
    "--tournament-type",
    "--tournament",
    default="std",
    type=click.Choice(["collusion", "std", "oneshot"]),
    help="The config to use. It can be collusion, std, or oneshot",
)
@click.option(
    "--timeout",
    "-t",
    default=-1,
    type=int,
    help="Timeout the whole tournament after the given number of seconds (0 for infinite)",
)
@click.option(
    "--configs",
    default=5,
    type=int,
    help="Number of unique configurations to generate.",
)
@click.option("--runs", default=2, help="Number of runs for each configuration")
@click.option(
    "--max-runs",
    default=-1,
    type=int,
    help="Maximum total number of runs. Zero or negative numbers mean no limit",
)
@click.option(
    "--competitors",
    default=None,
    help="A semicolon (;) separated list of agent types to use for the competition. You"
    " can also pass the special value default for the default builtin"
    " agents",
)
@click.option(
    "--non-competitors",
    default="",
    help="A semicolon (;) separated list of agent types to exist in the worlds as non-competitors (their scores will not be calculated).",
)
@click.option(
    "--log",
    "-l",
    type=click.Path(dir_okay=True, file_okay=False),
    default=default_tournament_path(),
    help="Default location to save logs (A folder will be created under it)",
)
@click.option(
    "--world-config",
    type=click.Path(dir_okay=False, file_okay=True),
    default=None,
    multiple=False,
    help="A file to load extra configuration parameters for world simulations from.",
)
@click.option(
    "--verbosity",
    default=1,
    type=int,
    help="verbosity level (from 0 == silent to 1 == world progress)",
)
@click.option(
    "--log-ufuns/--no-ufun-logs",
    default=False,
    help="Log ufuns into their own CSV file. Only effective if --debug is given",
)
@click.option(
    "--log-negs/--no-neg-logs",
    default=True,
    help="Log all negotiations. Only effective if --debug is given",
)
@click.option(
    "--compact/--debug",
    default=True,
    help="If True, effort is exerted to reduce the memory footprint whichincludes reducing logs dramatically.",
)
@click.option(
    "--raise-exceptions/--ignore-exceptions",
    default=True,
    help="Whether to ignore agent exceptions",
)
@click.option(
    "--path",
    default="",
    help="A path to be added to PYTHONPATH in which all competitors are stored. You can path a : separated list of "
    "paths on linux/mac and a ; separated list in windows",
)
@click.option(
    "--cw",
    default=1,
    type=int,
    help="Number of competitors to run at every world simulation. It must "
    "either be left at default or be a number > 1 and < the number "
    "of competitors passed using --competitors",
)
@click.option(
    "--parallel/--serial",
    default=True,
    help="Run a parallel/serial tournament on a single machine",
)
@click.option(
    "--output",
    default="",
    type=str,
    help="A file to save the final results to",
)
@click_config_file.configuration_option()
def tournament2023(
    name,
    steps,
    timeout,
    ttype,
    log,
    verbosity,
    runs,
    configs,
    max_runs,
    competitors,
    world_config,
    non_competitors,
    compact,
    log_ufuns,
    log_negs,
    raise_exceptions,
    path,
    cw,
    parallel,
    output,
):
    oneshot = ttype == "oneshot"
    if not competitors:
        competitors = DEFAULT_ONESHOT if oneshot else DEFAULT_STD_OLD
    if not non_competitors:
        non_competitors = _default_noncompetitor_names(2023, True) if oneshot else ";".join(DEFAULT_STD_NONCOMPETITORS_OLD)
    if len(output) == 0 or output == "none":
        output = None
    if output:
        output = Path(output).absolute()
        parent = output.parent
        parent.mkdir(exist_ok=True, parents=True)

    kwargs = {}
    if world_config is not None and len(world_config) > 0:
        for wc in world_config:
            kwargs.update(load(wc))
    log = _path(log)
    if len(path) > 0:
        sys.path.append(path)
    warning_n_runs = 2000
    if timeout <= 0:
        timeout = None
    if name == "random":
        name = unique_name(base="", rand_digits=0)
    if max_runs <= 0:
        max_runs = None
    if compact:
        log_ufuns = False

    reveal_names = True
    if not compact:
        verbosity = max(1, verbosity)

    worlds_per_config = None if max_runs is None else int(round(max_runs / (configs * runs)))

    all_competitors = competitors.split(";")
    for i, cp in enumerate(all_competitors):
        if "." not in cp:
            if oneshot:
                all_competitors[i] = ("scml.oneshot.agents.") + cp
            else:
                all_competitors[i] = ("scml.scml2020.agents.") + cp
    all_competitors_params = [{} for _ in range(len(all_competitors))]

    permutation_size = len(all_competitors)
    if cw > len(all_competitors):
        cw = len(all_competitors)
    recommended = runs * configs * permutation_size
    if worlds_per_config is not None and worlds_per_config < 1:
        print(
            f"You need at least {(configs * runs)} runs even with a single permutation of managers."
            f".\n\nSet --max-runs to at least {(configs * runs)} (Recommended {recommended})"
        )
        return

    if max_runs is not None and max_runs < recommended:
        print(f"You are running {max_runs} worlds only but it is recommended to set {max_runs} to at least {recommended}. Will continue")

    if ttype == "std":
        pass

    if worlds_per_config is None:
        n_worlds = permutation_size * runs * configs * nCr(len(all_competitors), cw)
        if n_worlds > warning_n_runs:
            print(
                f"You are running the maximum possible number of permutations for each configuration. This is roughly"
                f" {n_worlds} simulations (each for {steps} steps). That will take a VERY long time."
                f"\n\nYou can reduce the number of simulations by setting --configs>=1 (currently {configs}) or "
                f"--runs>= 1 (currently {runs}) to a lower value. "
                f"\nFinally, you can limit the maximum number of worlds to run by setting --max-runs=integer."
            )
            max_runs = int(
                input(
                    f"Input the maximum number of simulations to run. Zero to run all of the {n_worlds} "
                    f"simulations. ^C or a negative number to exit [0 : {n_worlds}]:"
                )
            )
            if max_runs == 0:
                max_runs = None
            if max_runs is not None and max_runs < 0:
                exit(0)
            worlds_per_config = None if max_runs is None else int(round(max_runs / (configs * runs)))

    non_competitor_params = None
    if len(non_competitors) < 1:
        non_competitors = None
    else:
        non_competitors = non_competitors.split(";")
        for i, cp in enumerate(non_competitors):
            if "." not in cp:
                if oneshot:
                    non_competitors[i] = ("scml.oneshot.agents.") + cp
                else:
                    non_competitors[i] = ("scml.scml2020.agents.") + cp

    if non_competitors is None:
        non_competitors = default_non_competitors(2023, True) if ttype == "oneshot" else DEFAULT_2021_NONCOMPETITORS
        non_competitor_params = tuple({} for _ in range(len(non_competitors)))
    print(f"Tournament will be run between {len(all_competitors)} agents: ")
    pprint(all_competitors)
    print("Non-competitors are: ")
    pprint(non_competitors)
    runner = anac2023_std if ttype == "std" else anac2023_collusion if ttype == "collusion" else anac2023_oneshot
    parallelism = "parallel" if parallel else "serial"
    prog_callback = print_world_progress if verbosity > 1 else None
    start = perf_counter()
    kwargs["round_robin"] = True
    results = runner(
        competitors=all_competitors,
        competitor_params=all_competitors_params,
        non_competitors=non_competitors,
        non_competitor_params=non_competitor_params,
        agent_names_reveal_type=reveal_names,
        n_competitors_per_world=cw,
        n_configs=configs,
        n_runs_per_world=runs,
        max_worlds_per_config=worlds_per_config,
        tournament_path=log,
        total_timeout=timeout,
        name=name,
        verbose=verbosity > 0,
        compact=compact,
        n_steps=steps,
        parallelism=parallelism,
        world_progress_callback=prog_callback,
        log_ufuns=log_ufuns,
        log_negotiations=log_negs,
        ignore_agent_exceptions=not raise_exceptions,
        ignore_contract_execution_exceptions=not raise_exceptions,
        ignore_simulation_exceptions=not raise_exceptions,
        ignore_negotiation_exceptions=not raise_exceptions,
        **kwargs,  # type: ignore
    )
    assert isinstance(results, TournamentResults)
    end_time = humanize_time(perf_counter() - start)
    display_results(results, "median", output)
    print(f"Finished in {end_time}")
    if results.path is not None:
        save_run_info(name, Path(results.path), "tournament")


def _run_anac_tournament_options(f):
    decorators = [
        click.option(
            "--name",
            "-n",
            default="random",
            help='The name of the tournament. The special value "random" will result in a random name',
        ),
        click.option(
            "--steps",
            "-s",
            default=10,
            type=int,
            help="Number of steps. If passed then --steps-min and --steps-max are ignored",
        ),
        click.option(
            "--ttype",
            "--tournament-type",
            "--tournament",
            default="std",
            type=click.Choice(["std", "oneshot"]),
            help="The config to use. It can be std, or oneshot",
        ),
        click.option(
            "--timeout",
            "-t",
            default=-1,
            type=int,
            help="Timeout for every world simulation (0 for infinite)",
        ),
        click.option(
            "--total-timeout",
            default=-1,
            type=int,
            help="Timeout the whole tournament after the given number of seconds (0 for infinite)",
        ),
        click.option(
            "--configs",
            default=None,
            type=int,
            help="Number of unique configurations to generate (default: the year runner's default, e.g. 20 for 2027).",
        ),
        click.option("--runs", default=2, help="Number of runs for each configuration"),
        click.option(
            "--max-runs",
            default=-1,
            type=int,
            help="Maximum total number of runs. Zero or negative numbers mean no limit",
        ),
        click.option(
            "--competitors",
            default=None,
            help="A semicolon (;) separated list of agent types to use for the competition. You"
            " can also pass the special value default for the default builtin"
            " agents",
        ),
        click.option(
            "--non-competitors",
            default="",
            help="A semicolon (;) separated list of agent types to exist in the worlds as non-competitors (their scores will not be calculated).",
        ),
        click.option(
            "--log",
            "-l",
            type=click.Path(dir_okay=True, file_okay=False),
            default=default_tournament_path(),
            help="Default location to save logs (A folder will be created under it)",
        ),
        click.option(
            "--world-config",
            type=click.Path(dir_okay=False, file_okay=True),
            default=None,
            multiple=False,
            help="A file to load extra configuration parameters for world simulations from.",
        ),
        click.option(
            "--verbosity",
            default=1,
            type=int,
            help="verbosity level (from 0 == silent to 1 == world progress)",
        ),
        click.option(
            "--log-ufuns/--no-ufun-logs",
            default=False,
            help="Log ufuns into their own CSV file. Only effective if --debug is given",
        ),
        click.option(
            "--log-negs/--no-neg-logs",
            default=True,
            help="Log all negotiations. Only effective if --debug is given",
        ),
        click.option(
            "--compact/--debug",
            default=True,
            help="If True, effort is exerted to reduce the memory footprint whichincludes reducing logs dramatically.",
        ),
        click.option(
            "--raise-exceptions/--ignore-exceptions",
            default=True,
            help="Whether to ignore agent exceptions",
        ),
        click.option(
            "--path",
            default="",
            help="A path to be added to PYTHONPATH in which all competitors are stored. You can path a : separated list of "
            "paths on linux/mac and a ; separated list in windows",
        ),
        click.option(
            "--cw",
            default=1,
            type=int,
            help="Number of competitors to run at every world simulation. It must "
            "either be left at default or be a number > 1 and < the number "
            "of competitors passed using --competitors",
        ),
        click.option(
            "--parallel/--serial",
            default=True,
            help="Run a parallel/serial tournament on a single machine",
        ),
        click.option(
            "--output",
            default="",
            type=str,
            help="A file to save the final results to",
        ),
        click_config_file.configuration_option(),
        click.option(
            "--reveal-names/--hide-names",
            default=None,
            help="Show agent types in agent names (e.g. 02Gr@0, for debugging) or hide them (e.g. 02@0). "
            "Default: hidden from 2027 (as in the official competition), shown for earlier years.",
        ),
    ]
    for decorator in reversed(decorators):
        f = decorator(f)
    return f


def _run_anac_tournament(
    year,
    name,
    steps,
    timeout,
    total_timeout,
    ttype,
    log,
    verbosity,
    runs,
    configs,
    max_runs,
    competitors,
    world_config,
    non_competitors,
    compact,
    log_ufuns,
    log_negs,
    raise_exceptions,
    path,
    cw,
    parallel,
    output,
    reveal_names=None,
):
    if configs is None:
        runner_ = {
            2024: (anac2024_oneshot, anac2024_std),
            2025: (anac2025_oneshot, anac2025_std),
            2026: (anac2026_oneshot, anac2026_std),
            2027: (anac2027_oneshot, anac2027_std),
        }[year][1 if ttype == "std" else 0]
        param = inspect.signature(runner_).parameters.get("n_configs")
        configs = 5 if param is None or param.default is inspect.Parameter.empty else param.default
    if reveal_names is None:
        reveal_names = _reveal_names_by_default(year)
    oneshot = ttype == "oneshot"
    if not competitors:
        competitors = DEFAULT_ONESHOT if oneshot else DEFAULT_STD
    if not non_competitors:
        non_competitors = _default_noncompetitor_names(year, oneshot)
    if len(output) == 0 or output == "none":
        output = None
    if output:
        output = Path(output).absolute()
        parent = output.parent
        parent.mkdir(exist_ok=True, parents=True)

    kwargs = {}
    if world_config is not None and len(world_config) > 0:
        for wc in world_config:
            kwargs.update(load(wc))
    log = _path(log)
    if len(path) > 0:
        sys.path.append(path)
    warning_n_runs = 2000
    if timeout <= 0:
        timeout = None
    if total_timeout <= 0:
        total_timeout = None
    if name == "random":
        name = unique_name(base="", rand_digits=0)
    if max_runs <= 0:
        max_runs = None
    if compact:
        log_ufuns = False

    if not compact:
        verbosity = max(1, verbosity)

    worlds_per_config = None if max_runs is None else int(round(max_runs / (configs * runs)))

    all_competitors = competitors.split(";")
    for i, cp in enumerate(all_competitors):
        if "." not in cp:
            if oneshot:
                all_competitors[i] = ("scml.oneshot.agents.") + cp
            else:
                all_competitors[i] = ("scml.std.agents.") + cp
    all_competitors_params = [{} for _ in range(len(all_competitors))]

    permutation_size = len(all_competitors)
    if cw > len(all_competitors):
        cw = len(all_competitors)
    recommended = runs * configs * permutation_size
    if worlds_per_config is not None and worlds_per_config < 1:
        print(
            f"You need at least {(configs * runs)} runs even with a single permutation of managers."
            f".\n\nSet --max-runs to at least {(configs * runs)} (Recommended {recommended})"
        )
        return

    if max_runs is not None and max_runs < recommended:
        print(f"You are running {max_runs} worlds only but it is recommended to set {max_runs} to at least {recommended}. Will continue")

    if ttype == "std":
        pass

    if worlds_per_config is None:
        n_worlds = permutation_size * runs * configs * nCr(len(all_competitors), cw)
        if n_worlds > warning_n_runs:
            print(
                f"You are running the maximum possible number of permutations for each configuration. This is roughly"
                f" {n_worlds} simulations (each for {steps} steps). That will take a VERY long time."
                f"\n\nYou can reduce the number of simulations by setting --configs>=1 (currently {configs}) or "
                f"--runs>= 1 (currently {runs}) to a lower value. "
                f"\nFinally, you can limit the maximum number of worlds to run by setting --max-runs=integer."
            )
            max_runs = int(
                input(
                    f"Input the maximum number of simulations to run. Zero to run all of the {n_worlds} "
                    f"simulations. ^C or a negative number to exit [0 : {n_worlds}]:"
                )
            )
            if max_runs == 0:
                max_runs = None
            if max_runs is not None and max_runs < 0:
                exit(0)
            worlds_per_config = None if max_runs is None else int(round(max_runs / (configs * runs)))

    non_competitor_params = None
    if len(non_competitors) < 1:
        non_competitors = None
    else:
        non_competitors = non_competitors.split(";")
        for i, cp in enumerate(non_competitors):
            if "." not in cp:
                if oneshot:
                    non_competitors[i] = ("scml.oneshot.agents.") + cp
                else:
                    non_competitors[i] = ("scml.std.agents.") + cp

    if non_competitors is None:
        non_competitors = default_non_competitors(year, ttype == "oneshot")
        non_competitor_params = tuple({} for _ in range(len(non_competitors)))
    print(f"Tournament will be run between {len(all_competitors)} agents: ")
    pprint(all_competitors)
    print("Non-competitors are: ")
    pprint(non_competitors)
    runner = {
        2024: (anac2024_oneshot, anac2024_std),
        2025: (anac2025_oneshot, anac2025_std),
        2026: (anac2026_oneshot, anac2026_std),
        2027: (anac2027_oneshot, anac2027_std),
    }[year][1 if ttype == "std" else 0]
    parallelism = "parallel" if parallel else "serial"
    prog_callback = print_world_progress if verbosity > 1 else None
    start = perf_counter()
    kwargs["round_robin"] = True

    if oneshot:
        kwargs.update({"storage_cost": 0, "storage_cost_dev": 0, "perishable": True})
    else:
        kwargs.update({"disposal_cost": 0, "disposal_cost_dev": 0, "perishable": False})
    results = runner(
        competitors=all_competitors,
        competitor_params=all_competitors_params,
        non_competitors=non_competitors,
        non_competitor_params=non_competitor_params,
        agent_names_reveal_type=reveal_names,
        n_competitors_per_world=cw,
        n_configs=configs,
        n_runs_per_world=runs,
        max_worlds_per_config=worlds_per_config,
        tournament_path=log,
        total_timeout=total_timeout,
        time_limit=timeout,
        name=name,
        verbose=verbosity > 0,
        compact=compact,
        n_steps=steps,
        parallelism=parallelism,
        world_progress_callback=prog_callback,
        log_ufuns=log_ufuns,
        log_negotiations=log_negs,
        ignore_agent_exceptions=not raise_exceptions,
        ignore_contract_execution_exceptions=not raise_exceptions,
        ignore_simulation_exceptions=not raise_exceptions,
        ignore_negotiation_exceptions=not raise_exceptions,
        **kwargs,  # type: ignore
    )
    end_time = humanize_time(perf_counter() - start)
    display_results(results, "median", output)
    print(f"Finished in {end_time}")
    assert isinstance(results, TournamentResults)
    save_run_info(name, results.path, "tournament")


@main.command(help="Runs an SCML2024 tournament")  # type: ignore
@_run_anac_tournament_options
def tournament2024(**kwargs):
    _run_anac_tournament(2024, **kwargs)


@main.command(help="Runs an SCML2025 tournament (same rules as 2024)")  # type: ignore
@_run_anac_tournament_options
def tournament2025(**kwargs):
    _run_anac_tournament(2025, **kwargs)


@main.command(help="Runs an SCML2026 tournament (same rules as 2025)")  # type: ignore
@_run_anac_tournament_options
def tournament2026(**kwargs):
    _run_anac_tournament(2026, **kwargs)


@main.command(help="Runs an SCML2027 tournament (same rules as 2026)")  # type: ignore
@_run_anac_tournament_options
def tournament2027(**kwargs):
    _run_anac_tournament(2027, **kwargs)


DEFAULT_ONESHOT_SELFPLAY = "GreedyOneShotAgent;RandDistOneShotAgent;EqualDistOneShotAgent;RandomOneShotAgent"
DEFAULT_STD_SELFPLAY = "GreedyStdAgent;RandomStdAgent;SyncRandomStdAgent"


def _split_competitors(values) -> list[str]:
    """Competitors given as repeated options, positional arguments and/or ';', ',' or space separated lists."""
    out = []
    for v in values:
        for part in str(v).replace(";", " ").replace(",", " ").split():
            if part:
                out.append(part)
    return out


def _run_selfplay(year, ttype, competitors, extra_competitors, configs, steps, isolation, path, parallel, jobs, seed, pythonpath, name):
    from scml.selfplay import selfplay_evaluation

    oneshot = ttype == "oneshot"
    names = _split_competitors(tuple(competitors) + tuple(extra_competitors))
    if not names:
        names = _split_competitors([DEFAULT_ONESHOT_SELFPLAY if oneshot else DEFAULT_STD_SELFPLAY])
    for p in (pythonpath or "").split(os.pathsep):
        if p:
            sys.path.append(p)
    if not path:
        path = default_tournament_path() / "selfplay" / (name or unique_name(f"selfplay{year}{ttype}", rand_digits=3, sep="-"))
    path = _path(str(path))
    print(f"Self-play evaluation ({ttype} {year}) of {len(names)} competitors on {configs} configs. Results in {path}")
    _start = perf_counter()
    results = selfplay_evaluation(
        names,
        track=ttype,
        year=year,
        n_configs=configs,
        n_steps=steps if steps and steps > 0 else None,
        isolation=isolation,
        parallelism="parallel" if parallel else "serial",
        n_jobs=jobs if jobs and jobs > 0 else None,
        path=path,
        seed=seed,
        verbose=True,
    )
    cols = [
        "rank",
        "competitor",
        "n_configs",
        "mean_factory_score",
        "mean_factory_score_low",
        "mean_factory_score_high",
        "normalized_welfare",
        "min_profit",
        "profit_std",
        "n_bankrupt",
        "agreement_fraction",
        "flagged",
    ]
    ranking = results.ranking()
    print(tabulate(ranking[[c for c in cols if c in ranking.columns]], headers="keys", tablefmt="psql", showindex=False))
    flagged = ranking[ranking["flagged"]] if "flagged" in ranking.columns else ranking.iloc[:0]
    for _, row in flagged.iterrows():
        print(f"[yellow]{row['competitor']} changed class/module state: {row['isolation_flags']}[/yellow]")
    if "error" in results.worlds.columns:
        for label, group in results.worlds[results.worlds["error"].fillna("") != ""].groupby("competitor"):
            print(f"[red]{label}: {len(group)} worlds failed, e.g. {group['error'].iloc[0]}[/red]")
    pw = results.pairwise()
    print(
        tabulate(
            pw[["a", "b", "n", "mean_diff", "a_wins", "b_wins", "p_value", "p_holm", "significant"]],
            headers="keys",
            tablefmt="psql",
            showindex=False,
        )
    )
    print(f"Finished in {humanize_time(perf_counter() - _start)}. Results saved to {path}")
    return results


def _selfplay_options(f):
    options = [
        click.option("--oneshot", "ttype", flag_value="oneshot", default=True, help="Evaluate on OneShot worlds (default)"),
        click.option("--std", "ttype", flag_value="std", help="Evaluate on Std worlds"),
        click.option(
            "--competitors",
            "-c",
            multiple=True,
            default=(),
            show_default=False,
            help="Competitor classes (full class names, or bare names of built-in agents). Repeat the option, separate "
            "names with ';' or ',', or list them after the option: --competitors A B C. Default: the built-in agents.",
        ),
        click.argument("extra_competitors", nargs=-1),
        click.option("--configs", default=20, type=int, help="Number of world configurations (every competitor plays all)"),
        click.option("--steps", default=0, type=int, help="Simulation steps (0: the year's tournament range)"),
        click.option(
            "--isolation",
            type=click.Choice(["check", "process", "off"]),
            default="check",
            help="check: flag class/module state changes; process: a fresh import of the competitor for every factory; off",
        ),
        click.option(
            "--path",
            default="",
            help="Results folder (configs, one file per finished world, CSV files). Running again with the same "
            "folder resumes. Default: a new folder under ~/negmas/logs/tournaments/selfplay",
        ),
        click.option("--parallel/--serial", default=True, help="Run worlds in parallel processes or serially"),
        click.option("--jobs", default=0, type=int, help="Worker processes in parallel mode (0: all cores)"),
        click.option("--seed", default=None, type=int, help="Base seed (default: random, saved in the results)"),
        click.option(
            "--pythonpath",
            default="",
            help="Folders to add to PYTHONPATH to find the competitors (separated by the OS path separator). "
            "(The tournament commands call this --path; here --path is the results folder.)",
        ),
        click.option("--name", default="", help="Name of the results folder when --path is not given"),
    ]
    for o in reversed(options):
        f = o(f)
    return f


@main.command(help="Self-play evaluation (SCML 2027): every factory runs its own independent copy of one competitor")  # type: ignore
@_selfplay_options
def selfplay2027(ttype, competitors, extra_competitors, configs, steps, isolation, path, parallel, jobs, seed, pythonpath, name):
    _run_selfplay(2027, ttype, competitors, extra_competitors, configs, steps, isolation, path, parallel, jobs, seed, pythonpath, name)


@main.command(help="Prints SCML version and NegMAS version")  # type: ignore
def version():
    print(f"SCML: {scml.__version__} (NegMAS: {negmas.__version__})")


if __name__ == "__main__":
    main()
