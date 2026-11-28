"""Pytest suite for wonderkid-forge (License Gate, Semantic Router, Adaptive Extractor, Persistent Ledger)."""
from pathlib import Path
from wonderkid_forge.engine import (
    AdaptiveDocExtractor,
    PersistentLedger,
    SemanticRouter,
    classify_license,
    compute_wonderkid_score,
)


def test_license_classification_tiers():
    assert classify_license("MIT")["tier"] == "PERMISSIVE_EMBED"
    assert classify_license("Apache-2.0")["tier"] == "PERMISSIVE_EMBED"
    assert classify_license("BSD-3-Clause")["tier"] == "PERMISSIVE_EMBED"
    assert classify_license("AGPL-3.0")["tier"] == "SIDECAR_ISOLATION"
    assert classify_license("GPL-3.0-only")["tier"] == "SIDECAR_ISOLATION"
    assert classify_license(None)["tier"] == "REVIEW_REQUIRED"


def test_wonderkid_score_prioritizes_elite_starrers_and_sweet_spot():
    early_elite = compute_wonderkid_score(stars=450, age_days=45, elite_count=2)
    mega_old = compute_wonderkid_score(stars=90000, age_days=1800, elite_count=0)
    assert early_elite > mega_old


def test_semantic_router_and_persistent_ledger(tmp_path: Path):
    router = SemanticRouter(prefer_model2vec=False)
    r_lean = router.route("Lean 4 LRAT SAT proof reflection certificate theorem prover")
    assert r_lean["best_target"] == "proofgate_lean_math"

    db = PersistentLedger(tmp_path / "ledger.db")
    db.upsert({
        "item_id": "github:leansolving/lrat-catcher",
        "platform": "github",
        "name": "leansolving/lrat-catcher",
        "url": "https://github.com/leansolving/lrat-catcher",
        "stars": 2,
        "language": "Lean",
        "license_spdx": "MIT",
        "wonderkid_score": 92.5,
        "best_target": r_lean["best_target"],
        "target_similarity": r_lean["similarity"],
        "status": "VERIFIED",
        "description": "Import SAT solver LRAT certificates into Lean 4 as theorems",
    })
    hits = db.search("Lean 4 SAT LRAT theorem", router=router, limit=3)
    assert len(hits) == 1
    assert hits[0]["name"] == "leansolving/lrat-catcher"
    assert db.summary()["total_items"] == 1


def test_adaptive_doc_extractor_html():
    sample = "<html><body><h1>Wonderkid Repo</h1><p>Zero-cost Rust AST call graph tool with 0.0000 USD runtime cost.</p></body></html>"
    out = AdaptiveDocExtractor.extract_html(sample, url="https://example.org/repo")
    assert "Wonderkid Repo" in out["headings"]
    assert "Rust AST" in out["markdown"]
