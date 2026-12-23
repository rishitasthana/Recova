"""Clause retrieval, deterministic build, guard citations, and numeric policy checks."""
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from recova.policy_config import (MAX_CONTACTS_PER_WEEK, MAX_RETRIES,
                                  MIN_RETRY_SPACING_HOURS, QUIET_HOURS_END,
                                  QUIET_HOURS_START, STALE_DAYS)
from recova.guard import GuardContext, validate
from recova.agent import AgentProposal
from recova.rag import build_index, search_policy


QUERIES = [
    ("number of retries capped per subscription", "RC-RETRY-01"),
    ("scheduled retry attempts separated by hours", "RC-RETRY-03"),
    ("insufficient funds balance replenishment later attempt", "RC-DECLINE-01"),
    ("card lost stolen permanent never retry", "RC-DECLINE-08"),
    ("grace period allows service to continue", "RC-GRACE-01"),
    ("escalate to a human after retry cap exhausted", "RC-ESCALATE-01"),
    ("no more than customer contacts rolling seven day period", "RC-CONTACT-01"),
    ("quiet hours run from configured timezone", "RC-CONTACT-02"),
    ("warm attentive tone high value customers", "RC-VALUE-01"),
    ("never invent discount offer coupon free period", "RC-TONE-05"),
    ("automated recovery stops when failure age greater than days", "RC-STALE-01"),
    ("expired card update payment method approved payment link", "RC-CARD-01"),
]


def test_known_policy_queries_hit_expected_clause_in_top_three(tmp_path):
    build_index(index_dir=tmp_path / "idx", embedder_name="hashing")
    for query, expected_id in QUERIES:
        results = search_policy(query, k=3, index_dir=tmp_path / "idx")
        assert expected_id in [result["id"] for result in results], query
        assert all(set(result) == {"id", "text", "source_doc", "score"} for result in results)


def test_policy_index_build_is_deterministic(tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    build_index(index_dir=left, embedder_name="hashing")
    build_index(index_dir=right, embedder_name="hashing")
    assert np.array_equal(np.load(left / "vectors.npy"), np.load(right / "vectors.npy"))
    assert (left / "metadata.json").read_bytes() == (right / "metadata.json").read_bytes()


def test_citation_validation_strips_fake_ids_and_counts_validity():
    proposal = AgentProposal(action="retry_scheduled", rationale="wait", policy_citations=["RC-RETRY-01", "FAKE-ID"])
    result = validate(proposal, GuardContext("soft", "unknown", 0, 0,
                                             known_policy_ids={"RC-RETRY-01"}))
    assert proposal.policy_citations == ["RC-RETRY-01"]
    assert result.citation_total == 2
    assert result.citation_valid == 1
    assert result.invalid_citations == ["FAKE-ID"]
    assert not result.allowed


def test_policy_docs_match_guard_config():
    root = Path("data/policies")
    retry = (root / "retry-cadence.md").read_text(encoding="utf-8")
    stale = (root / "stale-payment-handling.md").read_text(encoding="utf-8")
    contacts = (root / "contact-frequency-quiet-hours.md").read_text(encoding="utf-8")
    assert f"capped at {MAX_RETRIES} per subscription" in retry
    unit = "hour" if MIN_RETRY_SPACING_HOURS == 1 else "hours"
    assert f"at least {MIN_RETRY_SPACING_HOURS} {unit}" in retry
    assert f"greater than {STALE_DAYS} days" in stale
    assert f"no more than {MAX_CONTACTS_PER_WEEK} customer contacts" in contacts
    assert f"{QUIET_HOURS_START:02d}:00" in contacts
    assert f"{QUIET_HOURS_END:02d}:00" in contacts


def test_policy_search_api(test_db, tmp_path, monkeypatch):
    build_index(index_dir=tmp_path / "idx", embedder_name="hashing")
    monkeypatch.setenv("POLICY_INDEX_DIR", str(tmp_path / "idx"))
    from api.main import app
    with TestClient(app) as client:
        response = client.get("/policy/search", params={"q": "number of retries capped per subscription", "k": 3})
    assert response.status_code == 200
    assert "RC-RETRY-01" in [item["id"] for item in response.json()]

