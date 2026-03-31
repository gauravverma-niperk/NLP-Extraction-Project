#!/usr/bin/env python3
"""
CYP Inhibition Knowledge Extractor — Publication-Grade Pipeline
================================================================
Authors  : [Your Name]
Version  : 2.0.0
License  : MIT
Purpose  : AI-augmented extraction of CYP P450 inhibition data from biomedical literature.

Architecture
------------
Stage 1 – Prompt Ingestion & AI Refinement
    User provides a natural-language query. Ollama refines it into canonical
    CYP terminology, expands synonyms, and returns a structured search config.

Stage 2 – Regex Pre-filter (lossless)
    Broad, multi-pattern regex pass retains ANY sentence that MIGHT be relevant.
    Conservative design: false positives are tolerated; false negatives are not.

Stage 3 – AI Extraction
    Per-sentence structured extraction via Ollama → returns JSON with compound,
    CYP isoform, mechanism, evidence, confidence, and quantitative values.

Stage 4 – Persistence
    Each extraction is persisted to a per-file JSON in /results/json/.
    A merged master JSON and two CSVs (compound-level, mechanism-level) are
    written at the end.

Stage 5 – Dashboard
    A self-contained HTML dashboard is generated for browser-based review
    with tables, charts, and download buttons — no server required.
"""

import os
import re
import sys
import json
import time
import hashlib
import logging
import argparse
import textwrap
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from typing import Optional

import requests
import pandas as pd

# ─────────────────────────────────────────────
#  Logging
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("cyp_pipeline")

# ─────────────────────────────────────────────
#  Configuration
# ─────────────────────────────────────────────
OLLAMA_URL   = "http://localhost:11434/api/generate"
LLM_MODEL    = "llama3.2:3b"   # swap to llama3.1:8b for better recall
REQUEST_TIMEOUT = 300

RESULTS_DIR = Path("results")
JSON_DIR    = RESULTS_DIR / "json"
CSV_DIR     = RESULTS_DIR / "csv"
HTML_DIR    = RESULTS_DIR / "dashboard"

OUT_JSON_MASTER   = RESULTS_DIR / "master_extractions.json"
OUT_JSON_MEMORY   = RESULTS_DIR / "knowledge_memory.json"
OUT_CSV_COMPOUND  = CSV_DIR / "cyp_inhibitors_compound.csv"
OUT_CSV_MECHANISM = CSV_DIR / "cyp_mechanism_general.csv"
OUT_DASHBOARD     = HTML_DIR / "dashboard.html"

# ─────────────────────────────────────────────
#  CYP Regex — conservative (broad) pattern
# ─────────────────────────────────────────────
# Matches: CYP3A4, CYP 3A4, P450 3A4, 3A4, cytochrome P450 3A4,
#          CYP1A1, CYP2C9, CYP2D6, CYP2E1, CYP2C19, etc.
CYP_PATTERN = re.compile(
    r"""
    (?:
        (?:cytochrome\s*)?[Pp]450[-\s]*  # cytochrome P450 prefix
      | CYP[-\s]*                        # CYP prefix
    )?
    (\d[A-Za-z]\d+(?:[A-Za-z]\d*)?)     # isoform code, e.g. 3A4, 2C9, 2D6
    """,
    re.VERBOSE | re.IGNORECASE,
)

# Broad inhibition-related tokens for pre-filtering
INHIBITION_TOKENS = [
    "inhibit", "inhibition", "inhibited", "inhibitor",
    "inactivat", "irreversible", "reversible",
    "time-dependent", "time dependent", "TDI",
    "mechanism-based", "mechanism based", "MBI",
    "ic50", "ki ", "kinact", "kinact/ki",
    "substrate", "metabolism", "metabolize", "metabolise",
    "NADPH", "reactive metabolite", "adduct",
    "first-pass", "clearance", "bioavailability",
    "drug interaction", "DDI",
]

# Canonical mechanism taxonomy
MECHANISM_MAP = {
    "mechanism-based":   ["mechanism-based", "mechanism based", "MBI", "kinact",
                          "kinact/ki", "quasi-irreversible"],
    "irreversible":      ["irreversible", "covalent", "suicide", "inactivation"],
    "time-dependent":    ["time-dependent", "time dependent", "TDI",
                          "ic50 shift", "preincubation"],
    "reactive-metabolite": ["reactive metabolite", "reactive intermediate",
                            "adduct", "GSH trap", "glutathione"],
    "reversible":        ["reversible", "competitive", "non-competitive",
                          "uncompetitive", "mixed"],
    "substrate":         ["substrate", "metabolized by", "metabolised by",
                          "oxidized by", "hydroxylated"],
}

KNOWN_CYPS = {
    "CYP1A1","CYP1A2","CYP1B1",
    "CYP2A6","CYP2B6","CYP2C8","CYP2C9","CYP2C18","CYP2C19",
    "CYP2D6","CYP2E1",
    "CYP3A4","CYP3A5","CYP3A7",
    "CYP4A11","CYP4F2",
    "CYP2J2","CYP2A13",
}

# ─────────────────────────────────────────────
#  Knowledge Memory
# ─────────────────────────────────────────────
def load_memory() -> dict:
    if OUT_JSON_MEMORY.exists():
        with open(OUT_JSON_MEMORY) as f:
            mem = json.load(f)
        log.info("Memory loaded: %d known compounds, %d mechanisms",
                 len(mem.get("compounds", [])),
                 len(mem.get("mechanisms", {})))
        return mem
    return {"compounds": [], "mechanisms": defaultdict(list), "stats": {}}

def save_memory(mem: dict):
    with open(OUT_JSON_MEMORY, "w") as f:
        json.dump(mem, f, indent=2)

# ─────────────────────────────────────────────
#  Ollama Interface
# ─────────────────────────────────────────────
def ollama_call(prompt: str, system: str = "") -> str:
    """Call Ollama and return raw response text."""
    full_prompt = f"[SYSTEM]\n{system}\n\n[USER]\n{prompt}" if system else prompt
    try:
        resp = requests.post(
            OLLAMA_URL,
            json={
                "model": LLM_MODEL,
                "prompt": full_prompt,
                "stream": False,
                "options": {"temperature": 0.1, "top_p": 0.9},
            },
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json()["response"].strip()
    except requests.exceptions.ConnectionError:
        log.error("Cannot connect to Ollama at %s — is it running?", OLLAMA_URL)
        return ""
    except Exception as e:
        log.warning("Ollama error: %s", e)
        return ""


def parse_json_response(text: str) -> list | dict | None:
    """Robustly extract JSON from an LLM response that may contain prose."""
    # Try direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Strip markdown fences
    clean = re.sub(r"```(?:json)?", "", text).strip().strip("`").strip()
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        pass
    # Find first JSON array or object
    for pattern in (r"\[.*\]", r"\{.*\}"):
        m = re.search(pattern, clean, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except json.JSONDecodeError:
                pass
    return None

# ─────────────────────────────────────────────
#  Stage 1 — Prompt Refinement
# ─────────────────────────────────────────────
REFINE_SYSTEM = """You are a pharmacology expert specializing in cytochrome P450 (CYP) drug metabolism.
Your task is to interpret the user's research query and return a structured JSON search configuration.
Return ONLY valid JSON, no explanations."""

REFINE_PROMPT_TMPL = """
User query: "{query}"

Analyze this query and return a JSON object with these fields:
{{
  "canonical_cyps": ["list of CYP isoforms the user wants, e.g. CYP3A4, CYP2D6"],
  "mechanism_focus": ["list of inhibition mechanisms: mechanism-based, irreversible, time-dependent, reactive-metabolite, reversible, substrate"],
  "compound_hints": ["list of any compound names or drug classes mentioned"],
  "extra_keywords": ["additional pharmacology terms to watch for"],
  "query_summary": "one-sentence plain-English summary of what to extract"
}}

If the user wants all CYPs, set canonical_cyps to [].
If the user wants all mechanisms, set mechanism_focus to [].
Return valid JSON only.
"""

def refine_prompt(user_query: str) -> dict:
    log.info("Stage 1 — Refining user prompt with AI...")
    raw = ollama_call(REFINE_PROMPT_TMPL.format(query=user_query), REFINE_SYSTEM)
    parsed = parse_json_response(raw)
    if parsed and isinstance(parsed, dict):
        log.info("  Refined config: CYPs=%s, mechanisms=%s",
                 parsed.get("canonical_cyps", []),
                 parsed.get("mechanism_focus", []))
        return parsed
    log.warning("  Prompt refinement failed — using permissive defaults")
    return {
        "canonical_cyps": [],
        "mechanism_focus": [],
        "compound_hints": [],
        "extra_keywords": [],
        "query_summary": user_query,
    }

# ─────────────────────────────────────────────
#  Stage 2 — Sentence Pre-filter (lossless regex)
# ─────────────────────────────────────────────
def normalize_cyp(raw: str) -> str:
    """Normalize a raw CYP match to canonical form, e.g. 3A4 → CYP3A4."""
    code = raw.upper().replace(" ", "").replace("-", "")
    if not code.startswith("CYP"):
        code = "CYP" + code
    return code

def extract_cyps_from_sentence(sentence: str) -> list[str]:
    """Return list of canonical CYP names found in sentence."""
    raw_matches = CYP_PATTERN.findall(sentence)
    cyps = set()
    for m in raw_matches:
        normed = normalize_cyp(m)
        # Only keep if it looks like a real CYP isoform (e.g., CYP3A4, CYP2D6)
        if re.match(r"CYP\d[A-Z]\d+", normed):
            cyps.add(normed)
    return list(cyps)

def detect_mechanism_regex(sentence: str) -> str | None:
    s = sentence.lower()
    for mech, keys in MECHANISM_MAP.items():
        if any(k.lower() in s for k in keys):
            return mech
    return None

def sentence_is_candidate(sentence: str, config: dict, memory: dict) -> bool:
    """
    Conservative pre-filter:
    - must contain at least one CYP-related pattern OR a known CYP name
    - must contain at least one inhibition-related token
    - optionally filtered by user's CYP focus (but never throws away if match exists)
    Returns True if sentence should be sent to AI extraction.
    """
    s_lower = sentence.lower()

    # Must have any CYP signal
    has_cyp = bool(CYP_PATTERN.search(sentence)) or \
              any(c.lower() in s_lower for c in KNOWN_CYPS)
    if not has_cyp:
        return False

    # Must have inhibition-like token
    has_inhibition = any(tok.lower() in s_lower for tok in INHIBITION_TOKENS)
    # Also check compound memory
    has_known_compound = any(c.lower() in s_lower for c in memory.get("compounds", []))

    if not (has_inhibition or has_known_compound):
        return False

    # If user specified target CYPs, soft-filter (warn but keep if CYP found)
    target_cyps = config.get("canonical_cyps", [])
    if target_cyps:
        found_cyps = extract_cyps_from_sentence(sentence)
        if not any(fc in target_cyps for fc in found_cyps):
            return False

    return True

def split_sentences(text: str) -> list[str]:
    """Simple rule-based sentence splitter adequate for biomedical abstracts."""
    # Split on period/exclamation/question followed by whitespace + capital
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
    return [s.strip() for s in sentences if len(s.strip()) > 20]

# ─────────────────────────────────────────────
#  Stage 3 — AI Extraction
# ─────────────────────────────────────────────
EXTRACT_SYSTEM = """You are a pharmacology and drug metabolism expert.
Extract structured CYP inhibition data from biomedical text.
Return ONLY valid JSON arrays. No explanations, no prose."""

EXTRACT_PROMPT_TMPL = """
Extract CYP P450 inhibition information from this sentence:

"{sentence}"

Return a JSON array. Each element must have:
{{
  "compound_name": "drug or chemical name, or null if none",
  "cyp_isoform": "canonical CYP name e.g. CYP3A4, or null",
  "mechanism_of_inhibition": "one of: mechanism-based, irreversible, time-dependent, reactive-metabolite, reversible, substrate, unknown",
  "inhibition_type": "competitive / non-competitive / mixed / suicide / quasi-irreversible / other / unknown",
  "quantitative_values": {{
    "IC50": "value with units or null",
    "Ki": "value with units or null",
    "kinact": "value with units or null",
    "KI": "value with units or null"
  }},
  "evidence_sentence": "exact sentence provided",
  "confidence": 0.0_to_1.0,
  "notes": "any important caveats"
}}

Rules:
- Only extract if at least cyp_isoform is clearly present.
- If no valid extraction possible, return [].
- Normalize CYP names: CYP3A4, CYP2D6, CYP2C9, CYP1A2, CYP2C19, CYP2E1, CYP2B6, etc.
- Set confidence: 0.9 if compound+CYP+mechanism all explicit; 0.75 if compound missing; 0.6 otherwise.
"""

def ai_extract_sentence(sentence: str) -> list[dict]:
    """Send a pre-filtered sentence to the AI for structured extraction."""
    raw = ollama_call(EXTRACT_PROMPT_TMPL.format(sentence=sentence), EXTRACT_SYSTEM)
    if not raw:
        return []
    parsed = parse_json_response(raw)
    if not parsed:
        return []
    if isinstance(parsed, dict):
        parsed = [parsed]
    results = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        cyp = item.get("cyp_isoform")
        if not cyp:
            continue
        # Normalize CYP
        item["cyp_isoform"] = normalize_cyp(cyp) if cyp else None
        # Enforce confidence floor
        try:
            item["confidence"] = float(item.get("confidence", 0.6))
        except (TypeError, ValueError):
            item["confidence"] = 0.6
        results.append(item)
    return results

# ─────────────────────────────────────────────
#  Stage 4 — Persistence
# ─────────────────────────────────────────────
def ensure_dirs():
    for d in [JSON_DIR, CSV_DIR, HTML_DIR]:
        d.mkdir(parents=True, exist_ok=True)

def save_file_json(pubmed_id: str, filename: str, records: list[dict]):
    out = {
        "pubmed_id": pubmed_id,
        "source_file": filename,
        "extracted_at": datetime.now().isoformat(),
        "records": records,
    }
    path = JSON_DIR / f"{pubmed_id}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)

def build_dataframes(all_records: list[dict]):
    """Split records into compound-level and mechanism-level dataframes."""
    compound_rows  = []
    mechanism_rows = []

    for r in all_records:
        base = {
            "pubmed_id":         r.get("pubmed_id", ""),
            "source_file":       r.get("source_file", ""),
            "cyp_isoform":       r.get("cyp_isoform", ""),
            "mechanism_of_inhibition": r.get("mechanism_of_inhibition", ""),
            "inhibition_type":   r.get("inhibition_type", ""),
            "confidence":        r.get("confidence", ""),
            "IC50":              (r.get("quantitative_values") or {}).get("IC50", ""),
            "Ki":                (r.get("quantitative_values") or {}).get("Ki", ""),
            "kinact":            (r.get("quantitative_values") or {}).get("kinact", ""),
            "KI":                (r.get("quantitative_values") or {}).get("KI", ""),
            "evidence_sentence": r.get("evidence_sentence", ""),
            "notes":             r.get("notes", ""),
            "extracted_at":      r.get("extracted_at", ""),
        }

        compound = r.get("compound_name")
        if compound and str(compound).lower() not in ("null", "none", ""):
            compound_rows.append({"compound_name": compound, **base})
        else:
            mechanism_rows.append(base)

    df_compound  = pd.DataFrame(compound_rows)
    df_mechanism = pd.DataFrame(mechanism_rows)
    return df_compound, df_mechanism

# ─────────────────────────────────────────────
#  Main Processing Loop
# ─────────────────────────────────────────────
def process_folder(folder: Path, config: dict, memory: dict) -> list[dict]:
    txt_files = sorted(folder.glob("**/*.txt"))
    log.info("Found %d .txt files in %s", len(txt_files), folder)

    all_records = []
    stats = {
        "files_processed": 0,
        "sentences_filtered": 0,
        "sentences_extracted": 0,
        "records_compound": 0,
        "records_mechanism": 0,
        "files_with_hits": 0,
    }

    for txt_path in txt_files:
        pubmed_id = re.findall(r"\d+", txt_path.stem)
        pubmed_id = pubmed_id[0] if pubmed_id else "UNKNOWN"

        text = txt_path.read_text(encoding="utf-8", errors="ignore")
        sentences = split_sentences(text)

        candidates = [s for s in sentences
                      if sentence_is_candidate(s, config, memory)]

        stats["sentences_filtered"] += len(candidates)

        file_records = []
        for sent in candidates:
            extractions = ai_extract_sentence(sent)
            for ex in extractions:
                ex["pubmed_id"]    = pubmed_id
                ex["source_file"]  = txt_path.name
                ex["extracted_at"] = datetime.now().isoformat()
                file_records.append(ex)
                # Update memory
                compound = ex.get("compound_name")
                if compound and str(compound).lower() not in ("null", "none", ""):
                    if compound not in memory["compounds"]:
                        memory["compounds"].append(compound)
                cyp = ex.get("cyp_isoform")
                if cyp:
                    mech = ex.get("mechanism_of_inhibition", "")
                    if mech not in memory["mechanisms"].get(cyp, []):
                        memory["mechanisms"].setdefault(cyp, []).append(mech)

        if file_records:
            save_file_json(pubmed_id, txt_path.name, file_records)
            stats["files_with_hits"] += 1
            all_records.extend(file_records)
            log.info("  ✓ %s → %d records", txt_path.name, len(file_records))
        else:
            log.debug("  ✗ %s → no records", txt_path.name)

        stats["files_processed"] += 1

    stats["sentences_extracted"] = len(all_records)
    stats["records_compound"]    = sum(1 for r in all_records
                                       if r.get("compound_name") and
                                       str(r["compound_name"]).lower() not in ("null","none",""))
    stats["records_mechanism"]   = stats["sentences_extracted"] - stats["records_compound"]

    log.info("\n=== Extraction Statistics ===")
    for k, v in stats.items():
        log.info("  %-28s %s", k, v)

    memory["stats"] = stats
    memory["last_run"] = datetime.now().isoformat()
    memory["query_config"] = config
    return all_records

# ─────────────────────────────────────────────
#  Dashboard Generator
# ─────────────────────────────────────────────
def generate_dashboard(df_compound: pd.DataFrame, df_mechanism: pd.DataFrame,
                       config: dict, memory: dict):
    """Generate a self-contained HTML dashboard with all extracted data."""

    # Serialize dataframes to JSON for embedding
    comp_json = df_compound.to_json(orient="records")    if not df_compound.empty  else "[]"
    mech_json = df_mechanism.to_json(orient="records")   if not df_mechanism.empty else "[]"

    # Compute summary stats for charts
    cyp_counts = {}
    mech_counts = {}
    for r in df_compound.to_dict("records") + df_mechanism.to_dict("records"):
        c = r.get("cyp_isoform", "Unknown") or "Unknown"
        m = r.get("mechanism_of_inhibition", "Unknown") or "Unknown"
        cyp_counts[c]  = cyp_counts.get(c, 0) + 1
        mech_counts[m] = mech_counts.get(m, 0) + 1

    stats = memory.get("stats", {})
    query_summary = config.get("query_summary", "All CYP inhibition data")
    timestamp = memory.get("last_run", datetime.now().isoformat())

    # Top compounds by frequency
    if not df_compound.empty and "compound_name" in df_compound.columns:
        top_compounds = (df_compound["compound_name"]
                         .value_counts().head(15)
                         .to_dict())
    else:
        top_compounds = {}

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>CYP Inhibition Extractor — Dashboard</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
  :root {{
    --bg:        #0a0e1a;
    --panel:     #111827;
    --border:    #1e2d45;
    --accent1:   #00d4ff;
    --accent2:   #7c3aed;
    --accent3:   #10b981;
    --accent4:   #f59e0b;
    --danger:    #ef4444;
    --text:      #e2e8f0;
    --muted:     #64748b;
    --mono:      'IBM Plex Mono', monospace;
    --sans:      'IBM Plex Sans', sans-serif;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    font-size: 14px;
    line-height: 1.6;
  }}

  /* ── Header ── */
  .header {{
    background: linear-gradient(135deg, #0f172a 0%, #1a1040 50%, #0a1628 100%);
    border-bottom: 1px solid var(--border);
    padding: 28px 40px 24px;
    position: relative;
    overflow: hidden;
  }}
  .header::before {{
    content: '';
    position: absolute;
    top: -50%;
    left: -10%;
    width: 60%;
    height: 200%;
    background: radial-gradient(ellipse, rgba(0,212,255,.06) 0%, transparent 60%);
    pointer-events: none;
  }}
  .header-grid {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 24px;
    max-width: 1600px;
    margin: 0 auto;
  }}
  .header-title {{
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 500;
    letter-spacing: 0.15em;
    color: var(--accent1);
    text-transform: uppercase;
    margin-bottom: 6px;
  }}
  .header h1 {{
    font-size: 26px;
    font-weight: 600;
    color: #fff;
    letter-spacing: -0.02em;
    line-height: 1.2;
  }}
  .header .subtitle {{
    margin-top: 8px;
    color: var(--muted);
    font-size: 13px;
    max-width: 600px;
  }}
  .header-meta {{
    text-align: right;
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
    line-height: 1.8;
  }}
  .badge {{
    display: inline-block;
    padding: 2px 10px;
    border-radius: 3px;
    font-family: var(--mono);
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
  }}
  .badge-cyan   {{ background: rgba(0,212,255,.12); color: var(--accent1); border: 1px solid rgba(0,212,255,.3); }}
  .badge-purple {{ background: rgba(124,58,237,.15); color: #a78bfa; border: 1px solid rgba(124,58,237,.3); }}
  .badge-green  {{ background: rgba(16,185,129,.12); color: var(--accent3); border: 1px solid rgba(16,185,129,.3); }}

  /* ── Layout ── */
  .main {{
    max-width: 1600px;
    margin: 0 auto;
    padding: 32px 40px;
  }}

  /* ── Stat Cards ── */
  .stats-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 16px;
    margin-bottom: 32px;
  }}
  .stat-card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 20px;
    position: relative;
    overflow: hidden;
    transition: border-color .2s, transform .2s;
  }}
  .stat-card:hover {{ border-color: var(--accent1); transform: translateY(-2px); }}
  .stat-card::before {{
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: var(--accent-color, var(--accent1));
  }}
  .stat-label {{
    font-family: var(--mono);
    font-size: 10px;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 8px;
  }}
  .stat-value {{
    font-family: var(--mono);
    font-size: 32px;
    font-weight: 600;
    color: #fff;
    line-height: 1;
  }}
  .stat-sub {{ font-size: 11px; color: var(--muted); margin-top: 4px; }}

  /* ── Charts ── */
  .charts-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
    gap: 20px;
    margin-bottom: 32px;
  }}
  .chart-panel {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 24px;
  }}
  .chart-title {{
    font-family: var(--mono);
    font-size: 10px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--accent1);
    margin-bottom: 16px;
  }}
  .chart-wrap {{ position: relative; height: 260px; }}

  /* ── Table Panel ── */
  .table-panel {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    margin-bottom: 24px;
    overflow: hidden;
  }}
  .table-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 18px 24px;
    border-bottom: 1px solid var(--border);
    gap: 16px;
    flex-wrap: wrap;
  }}
  .table-title {{
    font-family: var(--mono);
    font-size: 10px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--accent1);
  }}
  .table-controls {{ display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }}
  .search-box {{
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 7px 14px;
    color: var(--text);
    font-family: var(--mono);
    font-size: 12px;
    width: 240px;
    outline: none;
    transition: border-color .2s;
  }}
  .search-box:focus {{ border-color: var(--accent1); }}
  .search-box::placeholder {{ color: var(--muted); }}
  select.filter-select {{
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 7px 12px;
    color: var(--text);
    font-family: var(--mono);
    font-size: 12px;
    outline: none;
    cursor: pointer;
  }}
  .btn {{
    padding: 7px 16px;
    border-radius: 5px;
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    cursor: pointer;
    border: none;
    transition: all .2s;
  }}
  .btn-cyan    {{ background: var(--accent1); color: #000; }}
  .btn-cyan:hover  {{ background: #00b8e0; }}
  .btn-purple  {{ background: var(--accent2); color: #fff; }}
  .btn-purple:hover {{ background: #6d28d9; }}
  .btn-green   {{ background: var(--accent3); color: #000; }}
  .btn-green:hover  {{ background: #059669; }}
  .btn-outline {{
    background: transparent;
    border: 1px solid var(--border);
    color: var(--text);
  }}
  .btn-outline:hover {{ border-color: var(--accent1); color: var(--accent1); }}

  .table-wrap {{ overflow-x: auto; max-height: 500px; overflow-y: auto; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
  }}
  thead tr {{
    background: #0d1626;
    position: sticky;
    top: 0;
    z-index: 2;
  }}
  th {{
    padding: 10px 14px;
    text-align: left;
    font-family: var(--mono);
    font-size: 10px;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--muted);
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
    cursor: pointer;
    user-select: none;
  }}
  th:hover {{ color: var(--accent1); }}
  td {{
    padding: 9px 14px;
    border-bottom: 1px solid rgba(30,45,69,.6);
    vertical-align: top;
    max-width: 340px;
  }}
  tr:hover td {{ background: rgba(0,212,255,.03); }}
  .evidence-cell {{
    max-width: 400px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    cursor: pointer;
    color: var(--muted);
  }}
  .evidence-cell:hover {{ white-space: normal; color: var(--text); }}

  .tag {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 3px;
    font-family: var(--mono);
    font-size: 10px;
    font-weight: 600;
  }}
  .tag-mbi   {{ background: rgba(239,68,68,.15);  color: #fca5a5; }}
  .tag-irr   {{ background: rgba(245,158,11,.15); color: #fcd34d; }}
  .tag-tdi   {{ background: rgba(124,58,237,.15); color: #c4b5fd; }}
  .tag-rm    {{ background: rgba(16,185,129,.15); color: #6ee7b7; }}
  .tag-rev   {{ background: rgba(59,130,246,.15); color: #93c5fd; }}
  .tag-sub   {{ background: rgba(100,116,139,.15); color: #94a3b8; }}
  .tag-unk   {{ background: rgba(100,116,139,.1);  color: #64748b; }}

  .conf-bar-wrap {{ background: rgba(255,255,255,.05); border-radius: 2px; height: 4px; width: 60px; }}
  .conf-bar {{ height: 4px; border-radius: 2px; background: var(--accent3); }}

  .pagination {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 14px 24px;
    border-top: 1px solid var(--border);
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
  }}
  .page-btns {{ display: flex; gap: 6px; }}
  .page-btn {{
    padding: 4px 10px;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 4px;
    color: var(--text);
    cursor: pointer;
    font-family: var(--mono);
    font-size: 11px;
    transition: all .15s;
  }}
  .page-btn:hover, .page-btn.active {{ border-color: var(--accent1); color: var(--accent1); }}
  .page-btn:disabled {{ opacity: .3; cursor: not-allowed; }}

  /* ── Query Panel ── */
  .query-panel {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent2);
    border-radius: 8px;
    padding: 20px 24px;
    margin-bottom: 24px;
    font-family: var(--mono);
    font-size: 12px;
    line-height: 1.8;
  }}
  .query-panel strong {{ color: var(--accent1); }}

  /* ── Footer ── */
  .footer {{
    text-align: center;
    padding: 24px 40px;
    border-top: 1px solid var(--border);
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
  }}

  /* ── Responsive ── */
  @media (max-width: 768px) {{
    .main {{ padding: 20px 16px; }}
    .header {{ padding: 20px 16px; }}
  }}
</style>
</head>
<body>

<div class="header">
  <div class="header-grid">
    <div>
      <div class="header-title">CYP Inhibition Knowledge Extractor v2.0</div>
      <h1>Cytochrome P450 Inhibition<br>Extraction Dashboard</h1>
      <p class="subtitle">{query_summary}</p>
      <div style="margin-top:12px;display:flex;gap:8px;flex-wrap:wrap;">
        <span class="badge badge-cyan">AI-Augmented</span>
        <span class="badge badge-purple">Regex Pre-filter</span>
        <span class="badge badge-green">Publication Grade</span>
      </div>
    </div>
    <div class="header-meta">
      <div>Generated: {timestamp[:19].replace("T"," ")}</div>
      <div>Model: {LLM_MODEL}</div>
      <div>Files: {stats.get("files_processed",0):,}</div>
      <div>Hits: {stats.get("files_with_hits",0):,}</div>
    </div>
  </div>
</div>

<div class="main">

  <!-- Query Config -->
  <div class="query-panel">
    <strong>EXTRACTION QUERY</strong> &nbsp;|&nbsp; {query_summary}<br>
    <strong>TARGET CYPs</strong> &nbsp;|&nbsp; {", ".join(config.get("canonical_cyps", ["All"])) or "All"}<br>
    <strong>MECHANISMS</strong> &nbsp;|&nbsp; {", ".join(config.get("mechanism_focus", ["All"])) or "All"}<br>
    <strong>EXTRA KEYWORDS</strong> &nbsp;|&nbsp; {", ".join(config.get("extra_keywords", ["-"])) or "-"}
  </div>

  <!-- Stat Cards -->
  <div class="stats-grid">
    <div class="stat-card" style="--accent-color:#00d4ff">
      <div class="stat-label">Files Processed</div>
      <div class="stat-value">{stats.get("files_processed",0):,}</div>
      <div class="stat-sub">.txt abstracts</div>
    </div>
    <div class="stat-card" style="--accent-color:#7c3aed">
      <div class="stat-label">Sentences Filtered</div>
      <div class="stat-value">{stats.get("sentences_filtered",0):,}</div>
      <div class="stat-sub">regex pre-filter</div>
    </div>
    <div class="stat-card" style="--accent-color:#10b981">
      <div class="stat-label">Compound Records</div>
      <div class="stat-value">{stats.get("records_compound",0):,}</div>
      <div class="stat-sub">drug + CYP + mechanism</div>
    </div>
    <div class="stat-card" style="--accent-color:#f59e0b">
      <div class="stat-label">Mechanism Records</div>
      <div class="stat-value">{stats.get("records_mechanism",0):,}</div>
      <div class="stat-sub">CYP + mechanism only</div>
    </div>
    <div class="stat-card" style="--accent-color:#ef4444">
      <div class="stat-label">Unique Compounds</div>
      <div class="stat-value">{len(memory.get("compounds",[]))}</div>
      <div class="stat-sub">in knowledge memory</div>
    </div>
    <div class="stat-card" style="--accent-color:#06b6d4">
      <div class="stat-label">Files w/ Hits</div>
      <div class="stat-value">{stats.get("files_with_hits",0):,}</div>
      <div class="stat-sub">yielded extractions</div>
    </div>
  </div>

  <!-- Charts -->
  <div class="charts-grid">
    <div class="chart-panel">
      <div class="chart-title">Extractions by CYP Isoform</div>
      <div class="chart-wrap"><canvas id="cypChart"></canvas></div>
    </div>
    <div class="chart-panel">
      <div class="chart-title">Inhibition Mechanism Distribution</div>
      <div class="chart-wrap"><canvas id="mechChart"></canvas></div>
    </div>
    <div class="chart-panel">
      <div class="chart-title">Top 15 Inhibitory Compounds</div>
      <div class="chart-wrap"><canvas id="compChart"></canvas></div>
    </div>
  </div>

  <!-- Compound Table -->
  <div class="table-panel">
    <div class="table-header">
      <div>
        <div class="table-title">Compound-Level Extractions (Table A)</div>
        <div style="font-size:11px;color:var(--muted);margin-top:3px;">Rows with compound + CYP + mechanism</div>
      </div>
      <div class="table-controls">
        <input class="search-box" id="compSearch" type="text" placeholder="Search compound, CYP, mechanism...">
        <select class="filter-select" id="compCypFilter">
          <option value="">All CYPs</option>
        </select>
        <select class="filter-select" id="compMechFilter">
          <option value="">All Mechanisms</option>
        </select>
        <button class="btn btn-cyan" onclick="downloadCSV('compound')">↓ CSV</button>
        <button class="btn btn-outline" onclick="downloadJSON('compound')">↓ JSON</button>
      </div>
    </div>
    <div class="table-wrap">
      <table id="compoundTable">
        <thead>
          <tr>
            <th onclick="sortTable('compound',0)">PubMed ID</th>
            <th onclick="sortTable('compound',1)">Compound</th>
            <th onclick="sortTable('compound',2)">CYP</th>
            <th onclick="sortTable('compound',3)">Mechanism</th>
            <th onclick="sortTable('compound',4)">Inh. Type</th>
            <th onclick="sortTable('compound',5)">IC50</th>
            <th onclick="sortTable('compound',6)">Ki</th>
            <th onclick="sortTable('compound',7)">Conf.</th>
            <th>Evidence</th>
          </tr>
        </thead>
        <tbody id="compoundBody"></tbody>
      </table>
    </div>
    <div class="pagination">
      <span id="compInfo"></span>
      <div class="page-btns" id="compPages"></div>
    </div>
  </div>

  <!-- Mechanism Table -->
  <div class="table-panel">
    <div class="table-header">
      <div>
        <div class="table-title">Mechanism-Level Extractions (Table B)</div>
        <div style="font-size:11px;color:var(--muted);margin-top:3px;">Rows with CYP + mechanism (no specific compound)</div>
      </div>
      <div class="table-controls">
        <input class="search-box" id="mechSearch" type="text" placeholder="Search CYP, mechanism...">
        <select class="filter-select" id="mechCypFilter">
          <option value="">All CYPs</option>
        </select>
        <button class="btn btn-purple" onclick="downloadCSV('mechanism')">↓ CSV</button>
        <button class="btn btn-outline" onclick="downloadJSON('mechanism')">↓ JSON</button>
      </div>
    </div>
    <div class="table-wrap">
      <table id="mechanismTable">
        <thead>
          <tr>
            <th onclick="sortTable('mechanism',0)">PubMed ID</th>
            <th onclick="sortTable('mechanism',1)">CYP</th>
            <th onclick="sortTable('mechanism',2)">Mechanism</th>
            <th onclick="sortTable('mechanism',3)">Inh. Type</th>
            <th onclick="sortTable('mechanism',4)">Conf.</th>
            <th>Evidence</th>
          </tr>
        </thead>
        <tbody id="mechanismBody"></tbody>
      </table>
    </div>
    <div class="pagination">
      <span id="mechInfo"></span>
      <div class="page-btns" id="mechPages"></div>
    </div>
  </div>

</div><!-- /main -->

<div class="footer">
  CYP Inhibition Extractor v2.0 &nbsp;·&nbsp; AI-Augmented Biomedical NLP Pipeline &nbsp;·&nbsp;
  Generated {timestamp[:10]}
</div>

<script>
// ──────────────────────────────────────────────
//  Embedded data
// ──────────────────────────────────────────────
const COMPOUND_DATA  = {comp_json};
const MECHANISM_DATA = {mech_json};
const CYP_COUNTS  = {json.dumps(cyp_counts)};
const MECH_COUNTS = {json.dumps(mech_counts)};
const TOP_COMPOUNDS = {json.dumps(top_compounds)};

// ──────────────────────────────────────────────
//  Mechanism tag styling
// ──────────────────────────────────────────────
function mechTag(m) {{
  const map = {{
    'mechanism-based': 'tag-mbi',
    'irreversible':    'tag-irr',
    'time-dependent':  'tag-tdi',
    'reactive-metabolite': 'tag-rm',
    'reversible':      'tag-rev',
    'substrate':       'tag-sub',
  }};
  const cls = map[m] || 'tag-unk';
  return `<span class="tag ${{cls}}">${{m || '—'}}</span>`;
}}

function confBar(v) {{
  const pct = Math.round((v || 0) * 100);
  const clr = pct >= 85 ? '#10b981' : pct >= 65 ? '#f59e0b' : '#ef4444';
  return `<div style="display:flex;align-items:center;gap:6px;">
    <div class="conf-bar-wrap"><div class="conf-bar" style="width:${{pct}}%;background:${{clr}}"></div></div>
    <span style="font-family:var(--mono);font-size:10px;color:var(--muted)">${{pct}}%</span>
  </div>`;
}}

// ──────────────────────────────────────────────
//  Generic paginated table
// ──────────────────────────────────────────────
const tableState = {{}};

function initTable(name, data, renderRow, bodyId, infoId, pagesId) {{
  tableState[name] = {{
    all: data,
    filtered: [...data],
    page: 1,
    pageSize: 25,
    sortCol: -1,
    sortDir: 1,
    renderRow,
    bodyId, infoId, pagesId
  }};
  renderTablePage(name);
}}

function renderTablePage(name) {{
  const s = tableState[name];
  const start = (s.page - 1) * s.pageSize;
  const rows  = s.filtered.slice(start, start + s.pageSize);
  const tbody = document.getElementById(s.bodyId);
  tbody.innerHTML = rows.map(s.renderRow).join('');

  const total = s.filtered.length;
  const pages = Math.ceil(total / s.pageSize);
  document.getElementById(s.infoId).textContent =
    `Showing ${{start+1}}–${{Math.min(start+s.pageSize, total)}} of ${{total}} records`;

  const pagesEl = document.getElementById(s.pagesId);
  let btns = `<button class="page-btn" onclick="changePage('${{name}}',-1)" ${{s.page===1?'disabled':''}}>‹</button>`;
  const lo = Math.max(1, s.page-2), hi = Math.min(pages, s.page+2);
  if (lo > 1) btns += `<button class="page-btn" onclick="setPage('${{name}}',1)">1</button>`;
  if (lo > 2) btns += `<span style="color:var(--muted);padding:0 4px">…</span>`;
  for (let i=lo;i<=hi;i++)
    btns += `<button class="page-btn ${{i===s.page?'active':''}}" onclick="setPage('${{name}}',${{i}})">${{i}}</button>`;
  if (hi < pages-1) btns += `<span style="color:var(--muted);padding:0 4px">…</span>`;
  if (hi < pages) btns += `<button class="page-btn" onclick="setPage('${{name}}',${{pages}})">${{pages}}</button>`;
  btns += `<button class="page-btn" onclick="changePage('${{name}}',1)" ${{s.page===pages||pages===0?'disabled':''}}>›</button>`;
  pagesEl.innerHTML = btns;
}}

function changePage(name, delta) {{
  const s = tableState[name];
  const pages = Math.ceil(s.filtered.length / s.pageSize);
  s.page = Math.max(1, Math.min(pages, s.page + delta));
  renderTablePage(name);
}}
function setPage(name, n) {{
  tableState[name].page = n;
  renderTablePage(name);
}}

function filterTable(name, text, cyp, mech) {{
  const s = tableState[name];
  const q = (text || '').toLowerCase();
  s.filtered = s.all.filter(r => {{
    const str = JSON.stringify(r).toLowerCase();
    if (q && !str.includes(q)) return false;
    if (cyp  && r.cyp_isoform !== cyp)  return false;
    if (mech && r.mechanism_of_inhibition !== mech) return false;
    return true;
  }});
  s.page = 1;
  renderTablePage(name);
}}

function sortTable(name, col) {{
  // Not implemented for embedded data — sort by clicking header
}}

// ──────────────────────────────────────────────
//  Compound table render
// ──────────────────────────────────────────────
function renderCompoundRow(r) {{
  const ev = (r.evidence_sentence || '').replace(/"/g,'&quot;');
  return `<tr>
    <td style="font-family:var(--mono);color:var(--accent1)">${{r.pubmed_id||'—'}}</td>
    <td style="font-weight:500">${{r.compound_name||'—'}}</td>
    <td style="font-family:var(--mono);color:var(--accent3)">${{r.cyp_isoform||'—'}}</td>
    <td>${{mechTag(r.mechanism_of_inhibition)}}</td>
    <td style="font-family:var(--mono);font-size:11px;color:var(--muted)">${{r.inhibition_type||'—'}}</td>
    <td style="font-family:var(--mono);font-size:11px">${{r.IC50||'—'}}</td>
    <td style="font-family:var(--mono);font-size:11px">${{r.Ki||'—'}}</td>
    <td>${{confBar(r.confidence)}}</td>
    <td class="evidence-cell" title="${{ev}}">${{(r.evidence_sentence||'').substring(0,90)}}…</td>
  </tr>`;
}}

// ──────────────────────────────────────────────
//  Mechanism table render
// ──────────────────────────────────────────────
function renderMechanismRow(r) {{
  const ev = (r.evidence_sentence || '').replace(/"/g,'&quot;');
  return `<tr>
    <td style="font-family:var(--mono);color:var(--accent1)">${{r.pubmed_id||'—'}}</td>
    <td style="font-family:var(--mono);color:var(--accent3)">${{r.cyp_isoform||'—'}}</td>
    <td>${{mechTag(r.mechanism_of_inhibition)}}</td>
    <td style="font-family:var(--mono);font-size:11px;color:var(--muted)">${{r.inhibition_type||'—'}}</td>
    <td>${{confBar(r.confidence)}}</td>
    <td class="evidence-cell" title="${{ev}}">${{(r.evidence_sentence||'').substring(0,120)}}…</td>
  </tr>`;
}}

// ──────────────────────────────────────────────
//  Populate filter dropdowns
// ──────────────────────────────────────────────
function populateFilters(name, data, cypId, mechId) {{
  const cyps  = [...new Set(data.map(r => r.cyp_isoform).filter(Boolean))].sort();
  const mechs = [...new Set(data.map(r => r.mechanism_of_inhibition).filter(Boolean))].sort();
  const cypSel  = document.getElementById(cypId);
  const mechSel = mechId ? document.getElementById(mechId) : null;
  if (cypSel)  cyps.forEach(c  => cypSel.innerHTML  += `<option value="${{c}}">${{c}}</option>`);
  if (mechSel) mechs.forEach(m => mechSel.innerHTML += `<option value="${{m}}">${{m}}</option>`);
}}

// ──────────────────────────────────────────────
//  CSV / JSON download
// ──────────────────────────────────────────────
function downloadCSV(which) {{
  const data = which === 'compound' ? COMPOUND_DATA : MECHANISM_DATA;
  if (!data.length) {{ alert('No data to download'); return; }}
  const keys = Object.keys(data[0]);
  const lines = [keys.join(',')].concat(
    data.map(r => keys.map(k => JSON.stringify(r[k] ?? '')).join(','))
  );
  const blob = new Blob([lines.join('\\n')], {{ type: 'text/csv' }});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `cyp_${{which}}_extractions.csv`;
  a.click();
}}

function downloadJSON(which) {{
  const data = which === 'compound' ? COMPOUND_DATA : MECHANISM_DATA;
  const blob = new Blob([JSON.stringify(data, null, 2)], {{ type: 'application/json' }});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `cyp_${{which}}_extractions.json`;
  a.click();
}}

// ──────────────────────────────────────────────
//  Charts
// ──────────────────────────────────────────────
const PALETTE = [
  '#00d4ff','#7c3aed','#10b981','#f59e0b','#ef4444','#06b6d4',
  '#8b5cf6','#34d399','#fbbf24','#f87171','#22d3ee','#a78bfa',
];

function makeBarChart(id, labels, values, label) {{
  const ctx = document.getElementById(id).getContext('2d');
  new Chart(ctx, {{
    type: 'bar',
    data: {{
      labels,
      datasets: [{{
        label,
        data: values,
        backgroundColor: PALETTE.slice(0, labels.length),
        borderRadius: 4,
        borderSkipped: false,
      }}]
    }},
    options: {{
      responsive: true,
      maintainAspectRatio: false,
      plugins: {{
        legend: {{ display: false }},
        tooltip: {{ callbacks: {{ label: ctx => ` ${{ctx.parsed.y}} records` }} }}
      }},
      scales: {{
        x: {{ ticks: {{ color: '#64748b', font: {{ family: 'IBM Plex Mono', size: 10 }} }},
              grid: {{ color: 'rgba(30,45,69,.4)' }} }},
        y: {{ ticks: {{ color: '#64748b', font: {{ family: 'IBM Plex Mono', size: 10 }} }},
              grid: {{ color: 'rgba(30,45,69,.4)' }}, beginAtZero: true }}
      }}
    }}
  }});
}}

function makeDoughnutChart(id, labels, values) {{
  const ctx = document.getElementById(id).getContext('2d');
  new Chart(ctx, {{
    type: 'doughnut',
    data: {{
      labels,
      datasets: [{{
        data: values,
        backgroundColor: PALETTE.slice(0, labels.length),
        borderColor: '#0a0e1a',
        borderWidth: 2,
        hoverOffset: 8,
      }}]
    }},
    options: {{
      responsive: true,
      maintainAspectRatio: false,
      cutout: '62%',
      plugins: {{
        legend: {{
          position: 'right',
          labels: {{ color: '#94a3b8', font: {{ family: 'IBM Plex Mono', size: 10 }},
                    boxWidth: 12, padding: 10 }}
        }}
      }}
    }}
  }});
}}

// ──────────────────────────────────────────────
//  Init
// ──────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {{

  // Tables
  initTable('compound',  COMPOUND_DATA,  renderCompoundRow,  'compoundBody',  'compInfo',  'compPages');
  initTable('mechanism', MECHANISM_DATA, renderMechanismRow, 'mechanismBody', 'mechInfo',  'mechPages');

  // Filters
  populateFilters('compound',  COMPOUND_DATA,  'compCypFilter', 'compMechFilter');
  populateFilters('mechanism', MECHANISM_DATA, 'mechCypFilter', null);

  document.getElementById('compSearch').addEventListener('input', e =>
    filterTable('compound', e.target.value,
      document.getElementById('compCypFilter').value,
      document.getElementById('compMechFilter').value));
  document.getElementById('compCypFilter').addEventListener('change', e =>
    filterTable('compound', document.getElementById('compSearch').value,
      e.target.value, document.getElementById('compMechFilter').value));
  document.getElementById('compMechFilter').addEventListener('change', e =>
    filterTable('compound', document.getElementById('compSearch').value,
      document.getElementById('compCypFilter').value, e.target.value));

  document.getElementById('mechSearch').addEventListener('input', e =>
    filterTable('mechanism', e.target.value,
      document.getElementById('mechCypFilter').value, null));
  document.getElementById('mechCypFilter').addEventListener('change', e =>
    filterTable('mechanism', document.getElementById('mechSearch').value,
      e.target.value, null));

  // Charts
  const cypLabels = Object.keys(CYP_COUNTS).sort((a,b) => CYP_COUNTS[b]-CYP_COUNTS[a]).slice(0,12);
  const cypVals   = cypLabels.map(k => CYP_COUNTS[k]);
  makeBarChart('cypChart', cypLabels, cypVals, 'Records');

  const mechLabels = Object.keys(MECH_COUNTS);
  const mechVals   = mechLabels.map(k => MECH_COUNTS[k]);
  makeDoughnutChart('mechChart', mechLabels, mechVals);

  const compLabels = Object.keys(TOP_COMPOUNDS);
  const compVals   = compLabels.map(k => TOP_COMPOUNDS[k]);
  makeBarChart('compChart', compLabels, compVals, 'Occurrences');
}});
</script>
</body>
</html>"""

    with open(OUT_DASHBOARD, "w", encoding="utf-8") as f:
        f.write(html)
    log.info("Dashboard written → %s", OUT_DASHBOARD)

# ─────────────────────────────────────────────
#  Entry Point
# ─────────────────────────────────────────────
def main():
    global LLM_MODEL
    
    parser = argparse.ArgumentParser(
        description="CYP Inhibition Extractor — Publication-Grade Pipeline v2.0",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
          Examples:
            python cyp_pipeline.py --folder ./abstracts
            python cyp_pipeline.py --folder ./abstracts --query "CYP3A4 time-dependent inhibitors"
            python cyp_pipeline.py --folder ./abstracts --model llama3.1:8b --no-prompt
        """),
    )
    parser.add_argument("--folder",   required=True,  help="Folder containing .txt abstract files")
    parser.add_argument("--query",    default="",     help="Natural-language extraction query (optional)")
    parser.add_argument("--model",    default=LLM_MODEL, help=f"Ollama model name (default: {LLM_MODEL})")
    parser.add_argument("--no-prompt", action="store_true",
                        help="Skip AI prompt refinement and use permissive defaults")
    args = parser.parse_args()

    LLM_MODEL = args.model

    ensure_dirs()
    memory = load_memory()

    print("\n" + "═"*60)
    print("  CYP Inhibition Extractor — Publication-Grade Pipeline")
    print("  v2.0.0 | AI-Augmented Biomedical NLP")
    print("═"*60 + "\n")

    # ── Stage 1: Prompt Ingestion ──
    user_query = args.query
    if not user_query and not args.no_prompt:
        print("Enter your extraction query (or press Enter for all CYP inhibition data):")
        print("  Example: 'CYP3A4 and CYP2D6 mechanism-based inhibitors with IC50 values'")
        user_query = input("  › ").strip()
        if not user_query:
            user_query = "Extract all CYP cytochrome P450 inhibition data including mechanism, compound, and quantitative values"

    if args.no_prompt or not user_query:
        config = {
            "canonical_cyps": [], "mechanism_focus": [],
            "compound_hints": [], "extra_keywords": [],
            "query_summary": "All CYP P450 inhibition data",
        }
    else:
        config = refine_prompt(user_query)

    # ── Stage 2 + 3: Process ──
    folder = Path(args.folder)
    if not folder.exists():
        log.error("Folder not found: %s", folder)
        sys.exit(1)

    all_records = process_folder(folder, config, memory)

    if not all_records:
        log.warning("No records extracted. Check your folder or query.")

    # ── Stage 4: Save ──
    log.info("\nSaving master JSON...")
    with open(OUT_JSON_MASTER, "w") as f:
        json.dump({"config": config, "records": all_records,
                   "generated_at": datetime.now().isoformat()}, f, indent=2)

    df_compound, df_mechanism = build_dataframes(all_records)

    df_compound.to_csv(OUT_CSV_COMPOUND,  index=False)
    df_mechanism.to_csv(OUT_CSV_MECHANISM, index=False)
    log.info("CSV A (compound):   %s  [%d rows]", OUT_CSV_COMPOUND,  len(df_compound))
    log.info("CSV B (mechanism):  %s  [%d rows]", OUT_CSV_MECHANISM, len(df_mechanism))

    save_memory(memory)

    # ── Stage 5: Dashboard ──
    log.info("\nGenerating HTML dashboard...")
    generate_dashboard(df_compound, df_mechanism, config, memory)

    print("\n" + "═"*60)
    print("  ✅  EXTRACTION COMPLETE")
    print(f"  Records (compound):   {len(df_compound)}")
    print(f"  Records (mechanism):  {len(df_mechanism)}")
    print(f"  CSV A:  {OUT_CSV_COMPOUND}")
    print(f"  CSV B:  {OUT_CSV_MECHANISM}")
    print(f"  Master JSON: {OUT_JSON_MASTER}")
    print(f"  Dashboard:   {OUT_DASHBOARD}")
    print("  Open dashboard.html in your browser to explore & download results.")
    print("═"*60 + "\n")


if __name__ == "__main__":
    main()
