# wonderkid-forge

**Multi-platform open-source wonderkid hunter, CPU-native semantic router, zero-cash adaptive web extractor, and persistent AST/license fusion ledger.**

Most engineering teams bookmark promising GitHub repositories, Hugging Face micro-models, or `Show HN` drops—and promptly forget them. `wonderkid-forge` turns continuous open-source scouting into an executable R&D pipeline (`DISCOVERED -> VERIFIED -> CLONED_AUDITED -> FUSED_IN_PROD`) backed by a persistent SQLite WAL + FTS5 ledger at **0.0000 USD** runtime API cost.

## Core Architecture & Fused Open-Source Engines

`wonderkid-forge` fuses lightweight, permissive open-source building blocks into a single CLI and Python SDK:

1. **Elite Builder Star-Graph & Velocity Scoring:** Ranks emerging repositories (`2..3,500` stars) by overlap across elite builders' star graphs (`karpathy`, `simonw`, `BurntSushi`, `charliermarsh`, `samuelcolvin`, `jxnl`, `mitsuhiko`, `teorth`) plus daily star velocity.
2. **CPU Static Semantic Routing (`minishlab/potion-base-8M`):** Integrates [Model2Vec](https://huggingface.co/minishlab/potion-base-8M) (`MIT`, ~29 MB static embeddings on CPU) with a deterministic Blake2b trigram fallback for offline CI—routing every discovered repo or model directly to target R&D tracks (`proofgate_lean_math`, `temporal_gaba_memory`, `drift_watch_scraper`, `cloud_hub_mcp_plane`, `edge_cpu_smol_models`).
3. **Adaptive Zero-Cash Extraction (`Scrapling` + `Trafilatura`):** Combines [D4Vinci/Scrapling](https://github.com/D4Vinci/Scrapling) (`BSD-3-Clause`) DOM parsing with [adbar/trafilatura](https://github.com/adbar/trafilatura) (`Apache-2.0`) Markdown extraction.
4. **Automated `forge` Clone, License Gate & Polyglot Surface Audit:** Shallow-clones candidate repositories, classifies SPDX licenses into `PERMISSIVE_EMBED` (`MIT`, `Apache-2.0`, `BSD-3-Clause`) vs `SIDECAR_ISOLATION` (`AGPL-3.0`, `GPL-3.0`, `MPL-2.0`), inspects `pyproject.toml`, `Cargo.toml`, `lakefile.toml`, `lean-toolchain`, `server.json`, and Python AST entrypoints, and writes a `.wonderkid_blueprint.json` fusion card.

## Quickstart

```bash
pip install -e ".[full,dev]"
pytest -q

# Check ledger status
wonderkid status

# Hybrid FTS5 + Potion-8M semantic search
wonderkid search "Lean 4 SAT LRAT proof reflection"

# Shallow-clone, license-gate, and AST-audit candidate wonderkids
wonderkid forge leansolving/lrat-catcher epfl-lara/LeanProbe beyhangl/evalcraft

# Extract clean LLM-ready Markdown from any documentation or Show HN URL
wonderkid scrape https://github.com/CodeBendKit/codeseek
```

## License

MIT License — Copyright (c) 2026 Alp Albayrak (AlpLab Research).
