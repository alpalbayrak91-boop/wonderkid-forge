"""CLI entrypoint for wonderkid-forge (Scout + Semantic Route + Clone/Audit + Persistent Ledger)."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path

from wonderkid_forge.engine import (
    AdaptiveDocExtractor,
    PersistentLedger,
    RepoForgeAuditor,
    SemanticRouter,
    compute_wonderkid_score,
)

DEFAULT_HOME = Path(os.environ.get("WONDERKID_HOME", str(Path.home() / ".local" / "share" / "wonderkid-forge")))


def cmd_ingest(args: argparse.Namespace) -> None:
    ledger = PersistentLedger(Path(args.db))
    router = SemanticRouter(prefer_model2vec=not args.offline)
    catalog = json.loads(Path(args.catalog).read_text(encoding="utf-8"))
    star_graph_path = Path(args.star_graph) if args.star_graph and Path(args.star_graph).exists() else None
    elites_lookup: dict[str, list[str]] = {}
    if star_graph_path:
        sg = json.loads(star_graph_path.read_text(encoding="utf-8"))
        for item in sg.get("top_wonderkids", []):
            elites_lookup[item["full_name"]] = item.get("elite_starrers", [])

    now = dt.datetime.now(dt.timezone.utc)
    count = 0
    for r in catalog.get("verified_github", []):
        created_str = r.get("created_at") or now.isoformat()
        created = dt.datetime.fromisoformat(created_str.replace("Z", "+00:00"))
        age_days = max(1.0, (now - created).total_seconds() / 86400.0)
        elites = elites_lookup.get(r["full_name"], [])
        score = compute_wonderkid_score(int(r.get("stars") or 0), age_days, len(elites))
        route = router.route(f"{r['full_name']} {r.get('language') or ''} {r.get('description') or ''}")
        ledger.upsert({
            "item_id": f"github:{r['full_name']}",
            "platform": "github",
            "name": r["full_name"],
            "url": r["html_url"],
            "stars": r.get("stars", 0),
            "language": r.get("language") or "",
            "license_spdx": r.get("license") or "NOASSERTION",
            "elite_starrers": elites,
            "wonderkid_score": score,
            "best_target": route["best_target"],
            "target_similarity": route["similarity"],
            "status": "VERIFIED",
            "description": r.get("description") or "",
        })
        count += 1

    for m in catalog.get("hf_verified", []):
        route = router.route(f"{m['id']} {m.get('pipeline_tag') or ''} HuggingFace CPU model")
        ledger.upsert({
            "item_id": f"hf:{m['id']}",
            "platform": "huggingface",
            "name": m["id"],
            "url": m["url"],
            "stars": int(m.get("likes") or 0),
            "downloads": int(m.get("downloads") or 0),
            "language": "ONNX/Safetensors/GGUF",
            "license_spdx": "MIT" if "minishlab" in m["id"] or "hindsight" in m["id"] else "Apache-2.0",
            "wonderkid_score": 95.0,
            "best_target": route["best_target"],
            "target_similarity": route["similarity"],
            "status": "FUSED_IN_PROD" if m["id"] == "minishlab/potion-base-8M" else "VERIFIED",
            "description": f"Hugging Face CPU model ({m.get('pipeline_tag') or 'embeddings'}), downloads={m.get('downloads')}",
        })
        count += 1

    for h in catalog.get("hn_2026_github", []):
        route = router.route(f"{h.get('title') or ''} {h.get('url') or ''}")
        ledger.upsert({
            "item_id": f"showhn:{h['url']}",
            "platform": "hackernews_show_hn",
            "name": h.get("title", "").replace("Show HN: ", "").strip(),
            "url": h["url"],
            "stars": int(h.get("points") or 0),
            "language": "ShowHN",
            "license_spdx": "NOASSERTION",
            "wonderkid_score": round(40.0 + min(float(h.get("points") or 0) * 0.25, 60.0), 2),
            "best_target": route["best_target"],
            "target_similarity": route["similarity"],
            "status": "VERIFIED",
            "description": f"Show HN ({h.get('points')} pts) — {h.get('hn_url')}",
        })
        count += 1

    print(json.dumps({"ingested": count, "embedding_backend": router.backend, "summary": ledger.summary()}, ensure_ascii=False, indent=2))


def cmd_forge(args: argparse.Namespace) -> None:
    ledger = PersistentLedger(Path(args.db))
    router = SemanticRouter(prefer_model2vec=not args.offline)
    auditor = RepoForgeAuditor(Path(args.clones_dir))
    results = []
    for repo in args.repos:
        row = ledger.conn.execute("SELECT * FROM wonderkids WHERE item_id = ?", (f"github:{repo}",)).fetchone()
        lic_spdx = row["license_spdx"] if row else "NOASSERTION"
        bp = auditor.clone_and_audit(repo, license_spdx=lic_spdx)
        desc = (row["description"] if row else "") or f"Cloned wonderkid {repo}"
        route = router.route(f"{repo} {' '.join(bp['manifests'])} {desc}")
        ledger.upsert({
            "item_id": f"github:{repo}",
            "platform": "github",
            "name": repo,
            "url": f"https://github.com/{repo}",
            "stars": row["stars"] if row else 0,
            "language": row["language"] if row else "",
            "license_spdx": lic_spdx,
            "elite_starrers": json.loads(row["elite_starrers_json"]) if row else [],
            "wonderkid_score": row["wonderkid_score"] if row else 85.0,
            "best_target": route["best_target"],
            "target_similarity": route["similarity"],
            "status": "CLONED_AUDITED",
            "clone_path": bp["clone_path"],
            "head_sha": bp["head_sha"],
            "fusion_mode": bp["recommended_fusion_mode"],
            "description": desc,
            "blueprint": bp,
        })
        results.append(bp)
    print(json.dumps({"forged_count": len(results), "blueprints": results}, ensure_ascii=False, indent=2))


def cmd_search(args: argparse.Namespace) -> None:
    ledger = PersistentLedger(Path(args.db))
    router = SemanticRouter(prefer_model2vec=not args.offline)
    hits = ledger.search(args.query, router=router, limit=args.limit)
    slim = [
        {
            "name": h["name"],
            "platform": h["platform"],
            "url": h["url"],
            "stars": h["stars"],
            "license_tier": h["license_tier"],
            "status": h["status"],
            "best_target": h["best_target"],
            "search_score": h["search_score"],
            "head_sha": h["head_sha"],
        }
        for h in hits
    ]
    print(json.dumps({"query": args.query, "backend": router.backend, "results": slim}, ensure_ascii=False, indent=2))


def cmd_scrape(args: argparse.Namespace) -> None:
    res = AdaptiveDocExtractor.scrape_url(args.url)
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_status(args: argparse.Namespace) -> None:
    ledger = PersistentLedger(Path(args.db))
    print(json.dumps(ledger.summary(), ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(prog="wonderkid", description="Wonderkid Scout & R&D Productization CLI")
    parser.add_argument("--db", default=str(DEFAULT_HOME / "data" / "wonderkid_ledger.db"))
    parser.add_argument("--offline", action="store_true", help="Use deterministic trigram router without HF download")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest-catalog", help="Ingest verified multi-platform catalog into SQLite + Semantic Router")
    p_ing.add_argument("--catalog", required=True)
    p_ing.add_argument("--star-graph", default=str(DEFAULT_HOME / "data" / "github_star_graph_wave1.json"))
    p_ing.set_defaults(func=cmd_ingest)

    p_frg = sub.add_parser("forge", help="Shallow-clone, AST/manifest-audit, and generate Fusion Blueprints")
    p_frg.add_argument("repos", nargs="+")
    p_frg.add_argument("--clones-dir", default=str(DEFAULT_HOME / "clones"))
    p_frg.set_defaults(func=cmd_forge)

    p_srch = sub.add_parser("search", help="Hybrid FTS5 + Potion-8M CPU semantic search across ledger")
    p_srch.add_argument("query")
    p_srch.add_argument("--limit", type=int, default=8)
    p_srch.set_defaults(func=cmd_search)

    p_scr = sub.add_parser("scrape", help="Zero-cash Scrapling + Trafilatura adaptive Markdown extractor")
    p_scr.add_argument("url")
    p_scr.set_defaults(func=cmd_scrape)

    p_st = sub.add_parser("status", help="Show persistent ledger status and forged blueprints")
    p_st.set_defaults(func=cmd_status)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
