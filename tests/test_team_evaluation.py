from pathlib import Path

from src.evaluation.team_comparison import run_evaluation


def test_saved_team_comparison_is_reproducible_and_aligned():
    root = Path(__file__).resolve().parents[1]

    result = run_evaluation(root)

    assert result["status"] == "passed"
    assert result["test_examples"] == 812
    assert result["saved_metric_records_checked"] == 9
    assert result["comparison_tables_checked"] == 4
    assert result["external_evaluation_included"] is False
    assert result["models"]["BiLSTM"]["target_macro_f1_mean"] == 0.26123057252116794
    assert result["models"]["BiLSTM"]["target_macro_f1_std_sample"] == 0.050907824707107786
    assert result["selected_bilstm"]["seed"] == 42
    assert result["selected_bilstm"]["test_target_macro_f1"] == 0.3178639406668417
