from src.evaluator import compute_mae, compute_rmse, compute_coverage, build_evaluation_report


def test_mae():
    assert abs(compute_mae([4.0, 3.0], [3.5, 3.5]) - 0.5) < 1e-9


def test_rmse():
    assert compute_rmse([4.0], [3.0]) == 1.0


def test_coverage():
    assert compute_coverage(100, 80) == 0.8


def test_evaluation_report():
    results = [
        {"actual": 4.0, "predicted": 3.5, "user_type": "veteran_user"},
        {"actual": 3.0, "predicted": 3.0, "user_type": "new_user"},
    ]
    report = build_evaluation_report(results)
    assert "overall" in report
    assert "new_users" in report
    assert "veteran_users" in report
    assert report["overall"]["count"] == 2
