from click.testing import CliRunner
from pytest import mark

from scml.cli import main

# Every year has run/tournament commands. The std track ran every year (SCML2019/SCML2020-style until 2023, StdWorld
# from 2024); oneshot started in 2021; collusion ran 2019-2023; sabotage only in 2019.
STD_TEST_YEARS = list(range(2019, 2028))
ONESHOT_TEST_YEARS = list(range(2021, 2028))
TOURNAMENT_TRACKS = {
    2019: ("std", "collusion", "sabotage"),
    2020: ("std", "collusion"),
    2021: ("std", "collusion", "oneshot"),
    2022: ("std", "collusion", "oneshot"),
    2023: ("std", "collusion", "oneshot"),
}
TOURNAMENT_TRACKS |= dict.fromkeys(range(2024, 2028), ("oneshot", "std"))
# two competitors that do not overlap the default non-competitors of the SCML2020-style std/collusion tracks
OLD_STD_COMPETITORS = "DoNothingAgent;RandomAgent"


def test_every_year_has_commands():
    for year in range(2019, 2028):
        assert f"run{year}" in main.commands
        assert f"tournament{year}" in main.commands


def test_main():
    runner = CliRunner()
    result = runner.invoke(main, [])

    assert len(result.output) >= 0
    # Click returns exit code 2 when invoked without a subcommand (missing command)
    assert result.exit_code == 2


def test_help():
    runner = CliRunner()
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0
    output = result.output.split("\n")
    assert len(output) > 0
    assert output[-2].strip().startswith("version"), result.output


def test_versionm():
    runner = CliRunner()
    result = runner.invoke(main, ["version"])
    assert result.exit_code == 0
    output = result.output.split("\n")
    assert len(output) > 0
    assert output[0].strip().startswith("SCML")
    assert "NegMAS" in output[0].strip()


@mark.parametrize("year", STD_TEST_YEARS)
def test_run_std(year):
    runner = CliRunner()
    result = runner.invoke(main, [f"run{year}", "--steps", "5"])
    assert result.exit_code == 0, result.output
    for x in ("Running Time",):
        assert x in result.output
    for x in ("Winners:", "Welfare:", "Business size"):
        assert year in (2019, 2020) or x in result.output


@mark.parametrize("year", ONESHOT_TEST_YEARS)
def test_run_oneshot(year):
    runner = CliRunner()
    result = runner.invoke(main, [f"run{year}", "--oneshot", "--steps", "5"])
    assert result.exit_code == 0, result.output
    for x in ("Winners:", "Welfare:", "Running Time", "Business size"):
        assert x in result.output


@mark.parametrize("year,ttype", [(y, t) for y, ts in TOURNAMENT_TRACKS.items() if y < 2024 for t in ts])
def test_run_tournaments_before_2024(year, ttype):
    args = [f"tournament{year}", "--ttype", ttype, "--steps", "5", "--compact", "--serial", "--no-ufun-logs", "--no-neg-logs"]
    args += ["--configs", "1", "--runs", "1", "--max-runs", "4"]
    if year >= 2020 and ttype != "oneshot":
        args += ["--competitors", OLD_STD_COMPETITORS]
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    assert "Tournament will be run" in result.output


@mark.parametrize("year", [_ for _ in ONESHOT_TEST_YEARS if _ >= 2024])
def test_run_tournaments_oneshot(year):
    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            f"tournament{year}",
            "--no-ufun-logs",
            "--no-neg-logs",
            "--ttype",
            "oneshot",
            "--steps",
            "5",
            "--compact",
            "--serial",
            "--configs",
            "2",
        ],
    )
    assert result.exit_code == 0, result.output
    for x in ("Tournament will be run",):
        assert x in result.output


@mark.parametrize("year", [_ for _ in STD_TEST_YEARS if _ >= 2024])
def test_run_tournaments_std(year):
    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            f"tournament{year}",
            "--no-ufun-logs",
            "--no-neg-logs",
            "--ttype",
            "std",
            "--steps",
            "5",
            "--compact",
            "--serial",
            "--configs",
            "2",
        ],
    )
    assert result.exit_code == 0, result.output
    for x in ("Tournament will be run",):
        assert x in result.output
