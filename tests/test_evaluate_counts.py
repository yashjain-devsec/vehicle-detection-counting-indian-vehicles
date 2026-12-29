import pytest

from scripts.evaluate_counts import compare, error_percent, parse_truth

TOTALS = {"Left": {"down": 9, "up": 0}, "Right": {"down": 0, "up": 11}}


def test_misses_do_not_cancel_out():
    rows = compare(TOTALS, parse_truth(["Left.down=10", "Right.up=10"]))
    assert rows == [("Left.down", 10, 9), ("Right.up", 10, 11)]
    assert error_percent(rows) == pytest.approx(10.0)  # one missed + one extra, out of 20


def test_zero_hand_count_has_no_percentage():
    assert error_percent(compare(TOTALS, parse_truth(["Left.up=0"]))) is None


def test_bad_truth_rejected():
    for bad in ["Left=3", "Left.down", "Left.down=x"]:
        with pytest.raises(ValueError):
            parse_truth([bad])
    with pytest.raises(ValueError):
        compare(TOTALS, parse_truth(["Middle.down=1"]))
