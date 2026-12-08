import polars as pl

from logpulse.clean import clean_expr
from logpulse.orchestrator import NAMES, run


def _clean(text: str) -> str:
    return pl.DataFrame({"masked": [text]}).select(clean_expr().alias("c"))["c"][0]


def test_cleaning_steps():
    assert _clean("Lost task <NUM> in stage <NUM>: ExecutorLostFailure") == \
        "lost task placeholder stage placeholder executorlostfailure"
    assert _clean("Failed to connect to driver at <IP>, retrying ...") == "fail connect driver placeholder retry"


def test_same_failure_different_numbers_share_key():
    assert _clean("Exception in task <NUM> (TID <NUM>)") == _clean("Exception in task <NUM> (TID <NUM>)")


def test_dry_run_order(capsys):
    run(dry_run=True)
    lines = capsys.readouterr().out.strip().splitlines()
    assert [line.split()[0] for line in lines] == NAMES
