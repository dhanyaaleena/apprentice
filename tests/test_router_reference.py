from eval.router_reference import paired


def test_paired_difference_and_interval():
    a = {str(i): 1 for i in range(100)}
    b = {str(i): int(i < 90) for i in range(100)}
    r = paired(a, b)
    assert abs(r["diff"] - 0.10) < 1e-9 and r["tickets"] == 100
    assert r["lo"] <= r["diff"] <= r["hi"] and r["lo"] > 0


def test_paired_uses_shared_tickets_only():
    r = paired({"x": 1, "y": 0}, {"x": 0, "z": 1})
    assert r["tickets"] == 1 and r["diff"] == 1.0
