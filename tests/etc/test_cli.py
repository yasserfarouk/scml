from click.testing import CliRunner
from pytest import mark

from scml.cli import main

# STD_TEST_RANGE = (2019, 2025)
# ONESHOT_TEST_RANGE = (2021, 2025)

# Years with a CLI command (2025 ran on the 2024 rules; there was no 2026 competition)
STD_TEST_YEARS = [2024, 2027]
ONESHOT_TEST_YEARS = [2024, 2027]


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


@mark.parametrize("year", ONESHOT_TEST_YEARS)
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


@mark.parametrize("year", STD_TEST_YEARS)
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
