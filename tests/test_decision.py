"""OK/NG decision based on reject class names."""

from edge_cv_runtime.decision import decide
from edge_cv_runtime.postprocess import Detection


def test_decision_ok_without_reject_classes() -> None:
    det = Detection(0, 0, 10, 10, 0.9, 0, "person")
    result = decide([det], reject_classes=[], min_score=0.3)
    assert result.status == "OK"


def test_decision_ng_on_reject_class() -> None:
    det = Detection(0, 0, 10, 10, 0.9, 0, "person")
    result = decide([det], reject_classes=["person"], min_score=0.5)
    assert result.status == "NG"
    assert result.reasons
