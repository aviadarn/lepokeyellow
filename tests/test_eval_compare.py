from scripts.eval_compare import table


def test_table_layout():
    row = {"pred": 0.0123456, "tiles": 1.5, "rollout1": 0.9, "rollout8": 2.25, "stay8": 3.0, "map8": 0.875}
    report = {"runs": {"A": {"branch": row}, "B": {"branch": dict(row, pred=0.02)}}}
    lines = table(report).splitlines()
    assert lines[0].startswith("| run | test | pred |")
    assert lines[1].startswith("|---")
    assert len(lines) == 4
    assert lines[2].startswith("| A | branch | 0.012 | 1.500 |")
    assert lines[3].startswith("| B | branch | 0.020 |")
    assert lines[2].endswith("| 0.875 |")
