"""Core Scout, Semantic Router, Adaptive Scraper, Repo AST Auditor, and SQLite FTS5 Ledger.
# gemini 2026-11-28: Fuses GitHub Star-Graph + HF/HN + Scrapling + Trafilatura + Model2Vec Potion-8M.
"""
from __future__ import annotations

import ast
import datetime as dt
import hashlib
import json
import math
import re
import sqlite3
import subprocess
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import httpx
import trafilatura

PERMISSIVE_LICENSES = {"MIT", "Apache-2.0", "BSD-3-Clause", "BSD-2-Clause", "ISC", "0BSD", "Unlicense"}
COPYLEFT_ISOLATE_LICENSES = {"AGPL-3.0", "AGPL-3.0-only", "AGPL-3.0-or-later", "GPL-3.0", "GPL-3.0-only", "GPL-2.0", "MPL-2.0", "LGPL-3.0"}

DEFAULT_PORTFOLIO_TARGETS = {
    "proofgate_lean_math": "Lean 4 formal verification, SAT LRAT pseudo-Boolean certificates, Erdos combinatorics, graph isomorphism, OEIS sequences, tactic synthesis",
    "temporal_gaba_memory": "Autonomous AI agent temporal graph memory, bitemporal Datalog, context compression, hallucination span grounding, deterministic pytest agent evals",
    "drift_watch_scraper": "Zero-cash web scraping, HTML to Markdown extraction, adaptive DOM drift healing, headless browser automation, policy and grant change detection",
    "cloud_hub_mcp_plane": "Model Context Protocol MCP servers, Rust code intelligence call graphs, PostgreSQL durable task queues, micro-VM agent sandboxes, MCP security firewall",
    "edge_cpu_smol_models": "CPU-first ONNX GGUF static embeddings, cross-encoder reranking, PDF LaTeX document layout parsing, local tool-calling micro language models",
}

UA = "Mozilla/5.0 (compatible; WonderkidForge/1.0; +https://github.com/alpalbayrak91-boop/wonderkid-forge)"


def classify_license(spdx: str | None) -> dict[str, str]:
    code = (spdx or "NOASSERTION").strip()
    if code in PERMISSIVE_LICENSES:
        return {"spdx": code, "tier": "PERMISSIVE_EMBED", "note": "Safe for direct library/module fusion with attribution."}
    if code in COPYLEFT_ISOLATE_LICENSES:
        return {"spdx": code, "tier": "SIDECAR_ISOLATION", "note": "Run behind IPC/CLI/HTTP/Docker boundary; do not statically link into MIT core."}
    return {"spdx": code, "tier": "REVIEW_REQUIRED", "note": "Inspect repository LICENSE file before redistribution."}


def compute_wonderkid_score(stars: int, age_days: float, elite_count: int = 0) -> float:
    age = max(1.0, float(age_days))
    velocity = stars / age
    sweet_spot = 28.0 if 2 <= stars <= 3500 else (10.0 if stars <= 12000 else 0.0)
    recency = 20.0 if age <= 180 else (10.0 if age <= 365 else 0.0)
    raw = (elite_count * 35.0) + min(velocity * 8.0, 55.0) + sweet_spot + recency
    return round(raw, 2)


class SemanticRouter:
    """Uses minishlab/potion-base-8M (Model2Vec CPU static embeddings) with deterministic trigram fallback."""

    def __init__(self, targets: dict[str, str] | None = None, prefer_model2vec: bool = True):
        self.targets = targets or DEFAULT_PORTFOLIO_TARGETS
        self.backend = "trigram_fallback"
        self._model = None
        self._target_vecs: dict[str, list[float]] = {}
        if prefer_model2vec:
            try:
                from model2vec import StaticModel
                self._model = StaticModel.from_pretrained("minishlab/potion-base-8M")
                self.backend = "model2vec:minishlab/potion-base-8M"
            except Exception:
                self._model = None
        for k, desc in self.targets.items():
            self._target_vecs[k] = self.embed(desc)

    def _trigram_vec(self, text: str, dim: int = 256) -> list[float]:
        clean = re.sub(r"\s+", " ", text.lower()).strip()
        vec = [0.0] * dim
        if len(clean) < 3:
            clean = clean.ljust(3)
        for i in range(len(clean) - 2):
            gram = clean[i : i + 3]
            idx = int(hashlib.blake2b(gram.encode("utf-8"), digest_size=4).hexdigest(), 16) % dim
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed(self, text: str) -> list[float]:
        if self._model is not None:
            arr = self._model.encode([text or ""])[0]
            vals = [float(x) for x in arr.tolist()]
            norm = math.sqrt(sum(v * v for v in vals)) or 1.0
            return [v / norm for v in vals]
        return self._trigram_vec(text or "")

    @staticmethod
    def cosine(a: list[float], b: list[float]) -> float:
        if len(a) != len(b) or not a:
            return 0.0
        return round(sum(x * y for x, y in zip(a, b)), 4)

    def route(self, text: str) -> dict[str, Any]:
        v = self.embed(text)
        scored = [(k, self.cosine(v, tv)) for k, tv in self._target_vecs.items()]
        scored.sort(key=lambda x: x[1], reverse=True)
        best_key, best_score = scored[0]
        return {
            "best_target": best_key,
            "similarity": best_score,
            "embedding_backend": self.backend,
            "runner_up": scored[1][0] if len(scored) > 1 else None,
        }


class AdaptiveDocExtractor:
    """Zero-cash webpage & README extractor fusing Scrapling DOM parser + Trafilatura Markdown."""

    @staticmethod
    def extract_html(html: str, url: str = "") -> dict[str, Any]:
        headings: list[str] = []
        engine_used = "trafilatura"
        try:
            from scrapling.parser import Adaptor
            doc = Adaptor(html, url=url or "https://example.org", auto_save=False)
            headings = [h.text.strip() for h in doc.css("h1, h2, h3") if h.text and h.text.strip()][:15]
            engine_used = "scrapling+trafilatura"
        except Exception:
            headings = re.findall(r"<h[1-3][^>]*>(.*?)</h[1-3]>", html, flags=re.I | re.S)[:10]
            headings = [re.sub(r"<[^>]+>", "", h).strip() for h in headings if h.strip()]

        md = trafilatura.extract(html, output_format="markdown", include_links=True, include_tables=True) or ""
        if not md.strip():
            md = re.sub(r"<[^>]+>", " ", html)
            md = re.sub(r"\s+", " ", md).strip()
        return {
            "engine": engine_used,
            "headings": headings[:12],
            "markdown": md.strip(),
            "char_count": len(md.strip()),
        }

    @classmethod
    def scrape_url(cls, url: str, timeout: float = 20.0) -> dict[str, Any]:
        with httpx.Client(follow_redirects=True, timeout=timeout, headers={"User-Agent": UA}) as client:
            resp = client.get(url)
            parsed = cls.extract_html(resp.text, url=url)
            parsed["url"] = url
            parsed["status_code"] = resp.status_code
            return parsed


class RepoForgeAuditor:
    """Clones a wonderkid repository and inspects manifests, AST symbols, MCP surfaces, and license gates."""

    def __init__(self, clones_dir: Path):
        self.clones_dir = Path(clones_dir)
        self.clones_dir.mkdir(parents=True, exist_ok=True)

    def clone_and_audit(self, full_name: str, license_spdx: str = "NOASSERTION") -> dict[str, Any]:
        safe_name = full_name.replace("/", "__")
        dest = self.clones_dir / safe_name
        url = f"https://github.com/{full_name}.git"
        if not (dest / ".git").exists():
            proc = subprocess.run(
                ["git", "clone", "--depth", "1", url, str(dest)],
                capture_output=True,
                text=True,
                timeout=90,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"git clone failed for {full_name}: {proc.stderr.strip()}")

        commit_proc = subprocess.run(["git", "-C", str(dest), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
        head_sha = commit_proc.stdout.strip() if commit_proc.returncode == 0 else "unknown"

        manifests = [p.name for p in [
            dest / "pyproject.toml",
            dest / "Cargo.toml",
            dest / "lakefile.toml",
            dest / "lakefile.lean",
            dest / "lean-toolchain",
            dest / "package.json",
            dest / "server.json",
            dest / "Dockerfile",
        ] if p.exists()]

        counts = {"py": 0, "rs": 0, "lean": 0, "ts": 0, "go": 0, "c_cpp": 0}
        py_entrypoints: list[str] = []
        mcp_signals: list[str] = []

        for f in dest.rglob("*"):
            if not f.is_file() or ".git" in f.parts:
                continue
            suf = f.suffix.lower()
            if suf == ".py":
                counts["py"] += 1
                if len(py_entrypoints) < 20 and f.stat().st_size < 120_000:
                    try:
                        src = f.read_text(encoding="utf-8", errors="ignore")
                        if "FastMCP" in src or "mcp.server" in src or "list_tools" in src:
                            mcp_signals.append(str(f.relative_to(dest)))
                        tree = ast.parse(src)
                        for node in tree.body:
                            if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                                py_entrypoints.append(f"{f.name}:{node.name}")
                            elif isinstance(node, ast.FunctionDef) and node.name in {"main", "serve", "cli", "check", "verify"}:
                                py_entrypoints.append(f"{f.name}:{node.name}()")
                    except Exception:
                        pass
            elif suf == ".rs":
                counts["rs"] += 1
            elif suf == ".lean":
                counts["lean"] += 1
            elif suf in {".ts", ".tsx"}:
                counts["ts"] += 1
            elif suf == ".go":
                counts["go"] += 1
            elif suf in {".c", ".cc", ".cpp", ".h", ".hpp"}:
                counts["c_cpp"] += 1

        lean_toolchain = ""
        if (dest / "lean-toolchain").exists():
            lean_toolchain = (dest / "lean-toolchain").read_text(encoding="utf-8", errors="ignore").strip()

        lic_info = classify_license(license_spdx)
        integration_mode = (
            "lean4_lake_dependency"
            if counts["lean"] > 0
            else "mcp_gateway_tool"
            if mcp_signals or "server.json" in manifests
            else "rust_cli_binary"
            if "Cargo.toml" in manifests and counts["rs"] > 0
            else "python_sdk_module"
            if "pyproject.toml" in manifests or counts["py"] > 0
            else "standalone_service"
        )

        blueprint = {
            "full_name": full_name,
            "clone_path": str(dest),
            "head_sha": head_sha,
            "manifests": manifests,
            "file_counts": counts,
            "lean_toolchain": lean_toolchain,
            "mcp_signals": mcp_signals[:8],
            "py_symbols_sample": py_entrypoints[:12],
            "license_gate": lic_info,
            "recommended_fusion_mode": integration_mode,
            "audited_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        (dest / ".wonderkid_blueprint.json").write_text(json.dumps(blueprint, ensure_ascii=False, indent=2))
        return blueprint


class PersistentLedger:
    """SQLite WAL + FTS5 persistent wonderkid registry ensuring zero forgotten research across waves."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS wonderkids (
                item_id TEXT PRIMARY KEY,
                platform TEXT NOT NULL,
                name TEXT NOT NULL,
                url TEXT NOT NULL,
                stars INTEGER DEFAULT 0,
                downloads INTEGER DEFAULT 0,
                language TEXT DEFAULT '',
                license_spdx TEXT DEFAULT 'NOASSERTION',
                license_tier TEXT DEFAULT 'REVIEW_REQUIRED',
                elite_starrers_json TEXT DEFAULT '[]',
                wonderkid_score REAL DEFAULT 0.0,
                best_target TEXT DEFAULT '',
                target_similarity REAL DEFAULT 0.0,
                status TEXT DEFAULT 'DISCOVERED',
                clone_path TEXT DEFAULT '',
                head_sha TEXT DEFAULT '',
                fusion_mode TEXT DEFAULT '',
                description TEXT DEFAULT '',
                blueprint_json TEXT DEFAULT '{}',
                first_seen_utc TEXT NOT NULL,
                updated_utc TEXT NOT NULL
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS wonderkids_fts USING fts5(
                item_id UNINDEXED,
                name,
                description,
                best_target,
                fusion_mode
            );
            """
        )
        self.conn.commit()

    def upsert(self, record: dict[str, Any]) -> None:
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        item_id = record["item_id"]
        existing = self.conn.execute("SELECT first_seen_utc, status, clone_path, head_sha, blueprint_json, fusion_mode FROM wonderkids WHERE item_id = ?", (item_id,)).fetchone()
        first_seen = existing["first_seen_utc"] if existing else now
        status = record.get("status") or (existing["status"] if existing else "DISCOVERED")
        clone_path = record.get("clone_path") or (existing["clone_path"] if existing else "")
        head_sha = record.get("head_sha") or (existing["head_sha"] if existing else "")
        fusion_mode = record.get("fusion_mode") or (existing["fusion_mode"] if existing else "")
        blueprint_json = json.dumps(record["blueprint"], ensure_ascii=False) if "blueprint" in record else (existing["blueprint_json"] if existing else "{}")

        lic = classify_license(record.get("license_spdx"))
        self.conn.execute(
            """
            INSERT INTO wonderkids (
                item_id, platform, name, url, stars, downloads, language,
                license_spdx, license_tier, elite_starrers_json, wonderkid_score,
                best_target, target_similarity, status, clone_path, head_sha,
                fusion_mode, description, blueprint_json, first_seen_utc, updated_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(item_id) DO UPDATE SET
                stars=excluded.stars,
                downloads=excluded.downloads,
                language=excluded.language,
                license_spdx=excluded.license_spdx,
                license_tier=excluded.license_tier,
                elite_starrers_json=excluded.elite_starrers_json,
                wonderkid_score=excluded.wonderkid_score,
                best_target=excluded.best_target,
                target_similarity=excluded.target_similarity,
                status=excluded.status,
                clone_path=excluded.clone_path,
                head_sha=excluded.head_sha,
                fusion_mode=excluded.fusion_mode,
                description=excluded.description,
                blueprint_json=excluded.blueprint_json,
                updated_utc=excluded.updated_utc
            """,
            (
                item_id,
                record.get("platform", "github"),
                record["name"],
                record["url"],
                int(record.get("stars") or 0),
                int(record.get("downloads") or 0),
                record.get("language") or "",
                lic["spdx"],
                lic["tier"],
                json.dumps(record.get("elite_starrers") or [], ensure_ascii=False),
                float(record.get("wonderkid_score") or 0.0),
                record.get("best_target") or "",
                float(record.get("target_similarity") or 0.0),
                status,
                clone_path,
                head_sha,
                fusion_mode,
                record.get("description") or "",
                blueprint_json,
                first_seen,
                now,
            ),
        )
        self.conn.execute("DELETE FROM wonderkids_fts WHERE item_id = ?", (item_id,))
        self.conn.execute(
            "INSERT INTO wonderkids_fts (item_id, name, description, best_target, fusion_mode) VALUES (?, ?, ?, ?, ?)",
            (item_id, record["name"], record.get("description") or "", record.get("best_target") or "", fusion_mode),
        )
        self.conn.commit()

    def search(self, query: str, router: SemanticRouter | None = None, limit: int = 10) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM wonderkids").fetchall()
        if not rows:
            return []
        q_vec = router.embed(query) if router else None
        q_terms = [t.lower() for t in re.findall(r"\w+", query) if len(t) >= 2]
        scored = []
        for r in rows:
            d = dict(r)
            hay = f"{d['name']} {d['description']} {d['best_target']} {d['fusion_mode']}".lower()
            lex_hits = sum(1 for t in q_terms if t in hay)
            sem = router.cosine(q_vec, router.embed(hay)) if (router and q_vec) else 0.0
            rank = round((lex_hits * 0.35) + (sem * 0.65) + (min(d["wonderkid_score"], 150.0) / 1000.0), 4)
            d["search_score"] = rank
            scored.append(d)
        scored.sort(key=lambda x: x["search_score"], reverse=True)
        return scored[:limit]

    def summary(self) -> dict[str, Any]:
        total = self.conn.execute("SELECT COUNT(*) FROM wonderkids").fetchone()[0]
        by_status = {r[0]: r[1] for r in self.conn.execute("SELECT status, COUNT(*) FROM wonderkids GROUP BY status").fetchall()}
        by_platform = {r[0]: r[1] for r in self.conn.execute("SELECT platform, COUNT(*) FROM wonderkids GROUP BY platform").fetchall()}
        by_tier = {r[0]: r[1] for r in self.conn.execute("SELECT license_tier, COUNT(*) FROM wonderkids GROUP BY license_tier").fetchall()}
        by_target = {r[0]: r[1] for r in self.conn.execute("SELECT best_target, COUNT(*) FROM wonderkids GROUP BY best_target").fetchall()}
        forged = [dict(r) for r in self.conn.execute("SELECT name, url, stars, license_spdx, head_sha, fusion_mode, best_target FROM wonderkids WHERE status IN ('CLONED_AUDITED', 'FUSED_IN_PROD') ORDER BY wonderkid_score DESC").fetchall()]
        return {
            "total_items": total,
            "by_status": by_status,
            "by_platform": by_platform,
            "by_license_tier": by_tier,
            "by_portfolio_target": by_target,
            "forged_items": forged,
        }
