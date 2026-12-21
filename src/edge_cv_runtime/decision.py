"""Turn detections into an OK/NG inspection decision."""

from __future__ import annotations

from dataclasses import dataclass

from edge_cv_runtime.postprocess import Detection


@dataclass
class Decision:
    status: str
    reasons: list[str]

    def as_dict(self) -> dict:
        return {"status": self.status, "reasons": list(self.reasons)}


def decide(detections: list[Detection], reject_classes: list[str], min_score: float) -> Decision:
    if not reject_classes:
        return Decision(status="OK", reasons=["no reject classes configured"])

    reasons = []
    reject = {name.lower() for name in reject_classes}
    for det in detections:
        if det.score >= min_score and det.label.lower() in reject:
            reasons.append(f"{det.label}:{det.score:.2f}")
    if reasons:
        return Decision(status="NG", reasons=reasons)
    return Decision(status="OK", reasons=["no reject class above threshold"])
