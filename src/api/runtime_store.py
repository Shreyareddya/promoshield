"""Persistent JSON Runtime Store for Live Investigations, Review Queue, and Audit Logs."""

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import duckdb

from src.utils.logger import get_logger

logger = get_logger("RuntimeStore")

RUNTIME_STATE_PATH = Path("data/processed/runtime_state.json")
UNLABELED_PRED_PATH = Path("data/processed/unlabeled_predictions.parquet")
_lock = threading.Lock()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _build_initial_state() -> Dict[str, Any]:
    """Seeds initial review queue and audit log from real Phase 16 scored users."""
    review_queue: List[Dict[str, Any]] = []
    audit_log: List[Dict[str, Any]] = []
    cases: Dict[str, Any] = {}
    pending_targets: Dict[str, Dict[str, Any]] = {}

    if UNLABELED_PRED_PATH.exists():
        try:
            con = duckdb.connect()
            top_rows = con.execute(
                f"""
                SELECT user_id, community_id, degree, transaction_count, calibrated_risk_score, risk_tier, recommended_action
                FROM read_parquet('{UNLABELED_PRED_PATH.as_posix()}')
                ORDER BY calibrated_risk_score DESC, degree DESC
                LIMIT 5
                """
            ).fetchdf()
            for idx, r in top_rows.iterrows():
                uid = int(r["user_id"])
                cid = int(r["community_id"])
                score = float(r["calibrated_risk_score"])
                deg = int(r["degree"])
                tx = int(r["transaction_count"])
                case_id = f"CASE-INIT-{uid}"
                queue_id = f"RQ-{idx + 1:03d}"
                now = _utc_now()
                rec_action = "LIMIT_PROMO" if score >= 0.80 else "MANUAL_REVIEW"

                review_queue.append(
                    {
                        "queue_id": queue_id,
                        "case_id": case_id,
                        "user_id": uid,
                        "risk_score": round(score, 4),
                        "recommended_action": rec_action,
                        "top_flags": [
                            f"Community #{cid} Collusion Signal",
                            f"Graph Degree={deg}, Txns={tx}",
                        ],
                        "submitted_at": now,
                        "status": "PENDING",
                    }
                )
                audit_log.append(
                    {
                        "id": f"LOG-INIT-{idx + 1:03d}",
                        "timestamp": now,
                        "agent_name": "BatchInferencePipeline",
                        "tool_called": "score_unlabeled_batch",
                        "arguments": {"user_id": uid, "community_id": cid},
                        "output_summary": f"calibrated_risk_score={score:.4f}, tier={r['risk_tier']}, action={rec_action}",
                        "case_id": case_id,
                    }
                )
        except Exception as e:
            logger.warning(f"Failed to seed runtime state from unlabeled_predictions: {e}")

    return {
        "cases": cases,
        "pending_targets": pending_targets,
        "review_queue": review_queue,
        "audit_log": audit_log,
    }


def _load_state() -> Dict[str, Any]:
    RUNTIME_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not RUNTIME_STATE_PATH.exists():
        state = _build_initial_state()
        _save_state(state)
        return state
    try:
        with open(RUNTIME_STATE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            data.setdefault("cases", {})
            data.setdefault("pending_targets", {})
            data.setdefault("review_queue", [])
            data.setdefault("audit_log", [])
            return data
    except Exception:
        state = _build_initial_state()
        _save_state(state)
        return state


def _save_state(state: Dict[str, Any]) -> None:
    RUNTIME_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RUNTIME_STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def register_investigation(target_type: str, target_id: int, priority: str = "normal") -> str:
    with _lock:
        state = _load_state()
        case_id = f"CASE-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{target_id}-{uuid.uuid4().hex[:4].upper()}"
        state["pending_targets"][case_id] = {
            "target_type": target_type,
            "target_id": int(target_id),
            "priority": priority,
            "created_at": _utc_now(),
        }
        _save_state(state)
        return case_id


def get_pending_target(case_id: str) -> Optional[Dict[str, Any]]:
    with _lock:
        state = _load_state()
        return state["pending_targets"].get(case_id)


def save_case_and_enqueue(case_record: Dict[str, Any], top_flags: Optional[List[str]] = None) -> None:
    with _lock:
        state = _load_state()
        case_id = case_record["case_id"]
        state["cases"][case_id] = case_record

        # Enqueue if not already present and recommended action requires human review
        existing = [q for q in state["review_queue"] if q["case_id"] == case_id]
        if not existing:
            queue_id = f"RQ-{len(state['review_queue']) + 1:03d}"
            state["review_queue"].insert(
                0,
                {
                    "queue_id": queue_id,
                    "case_id": case_id,
                    "user_id": int(case_record["user_id"]),
                    "risk_score": float(case_record["risk_score"]),
                    "recommended_action": case_record["recommended_action"],
                    "top_flags": top_flags or ["LangGraph Critic-Verified Investigation"],
                    "submitted_at": _utc_now(),
                    "status": "PENDING",
                },
            )
        _save_state(state)


def get_case(case_id: str) -> Optional[Dict[str, Any]]:
    with _lock:
        state = _load_state()
        return state["cases"].get(case_id)


def append_audit_entry(
    agent_name: str,
    tool_called: str,
    arguments: Dict[str, Any],
    output_summary: str,
    case_id: Optional[str] = None,
) -> Dict[str, Any]:
    with _lock:
        state = _load_state()
        entry = {
            "id": f"LOG-{uuid.uuid4().hex[:8].upper()}",
            "timestamp": _utc_now(),
            "agent_name": agent_name,
            "tool_called": tool_called,
            "arguments": arguments,
            "output_summary": output_summary,
            "case_id": case_id,
        }
        state["audit_log"].insert(0, entry)
        # Keep bounded to last 500 log records
        state["audit_log"] = state["audit_log"][:500]
        _save_state(state)
        return entry


def list_audit_logs(limit: int = 100) -> List[Dict[str, Any]]:
    with _lock:
        state = _load_state()
        return state["audit_log"][:limit]


def list_review_queue() -> List[Dict[str, Any]]:
    with _lock:
        state = _load_state()
        return state["review_queue"]


def record_review_decision(
    queue_id: str,
    decision: str,
    reviewer_notes: str,
    reviewer_id: str = "analyst_1",
) -> Optional[Dict[str, Any]]:
    status_map = {
        "APPROVE_RESTRICTION": "APPROVED",
        "DISMISS": "DISMISSED",
        "ESCALATE": "ESCALATED",
    }
    mapped_status = status_map.get(decision, "APPROVED")
    decided_at = _utc_now()

    with _lock:
        state = _load_state()
        target_item = None
        for item in state["review_queue"]:
            if item["queue_id"] == queue_id:
                item["status"] = mapped_status
                target_item = item
                break

        if target_item is None:
            return None

        case_id = target_item["case_id"]
        if case_id in state["cases"]:
            state["cases"][case_id]["human_verdict"] = decision
            state["cases"][case_id]["human_notes"] = reviewer_notes
            state["cases"][case_id]["status"] = mapped_status

        state["audit_log"].insert(
            0,
            {
                "id": f"LOG-{uuid.uuid4().hex[:8].upper()}",
                "timestamp": decided_at,
                "agent_name": f"HumanAnalyst({reviewer_id})",
                "tool_called": "submit_review_decision",
                "arguments": {"queue_id": queue_id, "decision": decision},
                "output_summary": f"status={mapped_status}, notes={reviewer_notes[:120]}",
                "case_id": case_id,
            },
        )
        state["audit_log"] = state["audit_log"][:500]
        _save_state(state)

        return {
            "queue_id": queue_id,
            "status": mapped_status,
            "decided_at": decided_at,
        }
