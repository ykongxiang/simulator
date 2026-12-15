import numpy as np
import pytest

from dyngen_simulator.cli import clock, selected_conditions


@pytest.mark.parametrize("times", [[], [0], [1, 2], [0, 1, 1], [0, float("nan")], [0, 0.001]])
def test_clock_rejects_invalid_grid(times):
    with pytest.raises(ValueError):
        clock(times, 1 / 120)


def test_clock_retains_physical_times():
    np.testing.assert_array_equal(clock([0, 8, 16, 96], 1 / 120), [0, 8, 16, 96])


def test_condition_selection_uses_names_and_retains_gene_identity(tmp_path):
    (tmp_path / "metadata").mkdir()
    (tmp_path / "metadata/conditions.csv").write_text(
        "condition,target,gene_index\nCONTROL,,0\nKO0003,G3,3\nKO0001,G1,1\n")
    rows = selected_conditions(tmp_path, "KO0001,CONTROL")
    assert [(r["condition"], r["gene_index"]) for r in rows] == [("KO0001", "1"), ("CONTROL", "0")]
    assert len(selected_conditions(tmp_path, "all")) == 3
    with pytest.raises(ValueError, match="Unknown"):
        selected_conditions(tmp_path, "KO0999")
    with pytest.raises(ValueError, match="unique"):
        selected_conditions(tmp_path, "CONTROL,CONTROL")
