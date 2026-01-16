#!/usr/bin/env python3
"""
Thesis MCP Server (stdio JSON-RPC 2.0)

Supports dual workspace with absolute paths:
- MCP_THESIS_DIR   -> /Users/.../Thesis
- MCP_THTHESIS_DIR -> /Users/.../THThesis

Tools implemented (matching your A–E list plus Kanban helper):
A) load_workspace_state, append_mcp_log
B) append_daily_notes, propose_research_phase_note
C) propose_state_update
D) academic_search, academic_fetch
E) code_read, code_edit_propose, code_edit_commit, run_task, summarize_results
F) append_thesis_kanban_conversation
"""

import sys, os, json, traceback, datetime, pathlib, subprocess, re, difflib, warnings
from typing import Any, Dict, Optional, List, Tuple
from urllib.parse import urlparse
import urllib.request
# Suppress warnings that can corrupt JSON-RPC streams if stderr is merged.
warnings.filterwarnings("ignore", message=".*NotOpenSSLWarning.*")
warnings.filterwarnings("ignore", message=".*urllib3 v2 only supports OpenSSL.*")
os.environ.setdefault("PYTHONWARNINGS", "ignore")
import requests

PROTOCOL_VERSION = "0.1"
SERVER_NAME = "thesis-mcp"
SERVER_VERSION = "1.3.0"


# ----------------- JSON-RPC helpers -----------------
def _eprint(*args):
    print(*args, file=sys.stderr)


def read_json_line() -> Optional[Dict[str, Any]]:
    line = sys.stdin.readline()
    if not line:
        return None
    line = line.strip()
    if not line:
        return None
    return json.loads(line)


def write_json(obj: Dict[str, Any]):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def rpc_result(id_, result):
    return {"jsonrpc": "2.0", "id": id_, "result": result}


def rpc_error(id_, code, message, data=None):
    err = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": id_, "error": err}


def now_date_str():
    return datetime.datetime.now().strftime("%Y-%m-%d")


# ----------------- Paths & IO -----------------
def get_roots() -> Tuple[pathlib.Path, pathlib.Path]:
    thesis_dir = os.environ.get("MCP_THESIS_DIR")
    ththesis_dir = os.environ.get("MCP_THTHESIS_DIR")
    if not thesis_dir or not ththesis_dir:
        raise RuntimeError("Missing env: MCP_THESIS_DIR and/or MCP_THTHESIS_DIR")
    thesis = pathlib.Path(thesis_dir).expanduser().resolve()
    ththesis = pathlib.Path(ththesis_dir).expanduser().resolve()
    return thesis, ththesis


def safe_join(root: pathlib.Path, rel: str) -> pathlib.Path:
    # rel can be "00_State/state.md" style
    p = (root / rel).resolve()
    if root not in p.parents and p != root:
        raise ValueError("Path escapes root")
    return p


def read_text(path: pathlib.Path, max_bytes=600_000) -> str:
    data = path.read_bytes()
    if len(data) > max_bytes:
        data = data[:max_bytes]
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("utf-8", errors="replace")


def write_text(path: pathlib.Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def append_text(path: pathlib.Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(text)


# ----------------- A) State & Memory -----------------
def tool_load_workspace_state(_: Dict[str, Any]) -> Dict[str, Any]:
    thesis, ththesis = get_roots()
    state_dir = thesis / "00_State"
    files = {
        "state": state_dir / "state.md",
        "decisions": state_dir / "decisions.md",
        "backlog": state_dir / "backlog.md",
        "constraints": state_dir / "constraints.md",
        "directory_structure": thesis / "Directory-Structure.md",
    }
    out = {k: (read_text(p) if p.exists() else "") for k, p in files.items()}
    return {
        "thesis_dir": str(thesis),
        "ththesis_dir": str(ththesis),
        "files": out,
        "summary_hint": "Return current research status / paused point / next steps based on backlog + state.",
    }


def tool_load_shorthand_rules(_: Dict[str, Any]) -> Dict[str, Any]:
    thesis, _ = get_roots()
    path = thesis / "shorthand.md"
    return {
        "path": str(path),
        "content": read_text(path) if path.exists() else "",
        "note": "These are the chat shorthand rules. Follow them for this session.",
    }


def tool_append_mcp_log(args: Dict[str, Any]) -> Dict[str, Any]:
    thesis, _ = get_roots()
    date = args.get("date") or now_date_str()
    content = args.get("content", "").rstrip() + "\n"
    path = thesis / "90_MCPLogs" / f"{date}.md"
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    append_text(path, f"\n## {stamp}\n{content}\n")
    return {"written_to": str(path)}


# ----------------- B) Thinking & Research record -----------------
def tool_append_daily_notes(args: Dict[str, Any]) -> Dict[str, Any]:
    thesis, _ = get_roots()
    content = args.get("content", "").rstrip() + "\n"
    path = thesis / "DailyNotes.md"
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    append_text(path, f"\n## {stamp}\n{content}\n")
    return {"written_to": str(path)}


DEFAULT_THESIS_KANBAN_PATH = "/Users/jerry/Desktop/THThesis/Thesis/Thesis Kanban.md"


def tool_append_thesis_kanban_conversation(args: Dict[str, Any]) -> Dict[str, Any]:
    thesis, _ = get_roots()
    rel_path = (args.get("path") or DEFAULT_THESIS_KANBAN_PATH).strip()
    lane = (args.get("lane") or "").strip()
    title = (args.get("title") or "").strip()
    checked = bool(args.get("checked", False))
    link = (args.get("link") or "").strip()
    notes = (args.get("notes") or "").strip()
    date = (args.get("date") or "").strip()

    if not lane or not title:
        raise ValueError("Missing required fields: lane and title")

    entry = f"- [{'x' if checked else ' '}] **{title}**"
    body_lines: List[str] = []
    if date:
        body_lines.append(date)
    if link:
        body_lines.append(link)
    if notes:
        for line in notes.splitlines():
            stripped = line.strip()
            if stripped:
                body_lines.append(stripped)
    if body_lines:
        entry += "<br><br>" + "<br>".join(body_lines)

    candidate = pathlib.Path(rel_path)
    path = candidate.expanduser().resolve() if candidate.is_absolute() else safe_join(thesis, rel_path)
    md = read_text(path) if path.exists() else ""
    lines = md.splitlines()

    lane_heading = f"## {lane}"

    def _find_heading_index(heading: str, start: int = 0, end: Optional[int] = None) -> Optional[int]:
        end = len(lines) if end is None else end
        for i in range(start, end):
            if lines[i].strip() == heading:
                return i
        return None

    lane_idx = _find_heading_index(lane_heading)
    if lane_idx is None:
        if lines and lines[-1].strip():
            lines.append("")
        lines.extend([lane_heading, ""])
        lane_idx = _find_heading_index(lane_heading)

    lane_end = len(lines)
    for i in range(lane_idx + 1, len(lines)):
        if lines[i].startswith("## ") and lines[i].strip() != lane_heading:
            lane_end = i
            break

    insert_pos = lane_end
    while insert_pos > lane_idx + 1 and lines[insert_pos - 1].strip() == "":
        insert_pos -= 1
    lines.insert(insert_pos, entry)

    write_text(path, "\n".join(lines).rstrip() + "\n")
    return {"written_to": str(path), "lane": lane, "entry": entry}


def tool_propose_research_phase_note(args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Proposes a formal note (does NOT write by default).
    Optionally can write if approval == "APPROVE_RESEARCH_PHASE_NOTE".
    """
    thesis, _ = get_roots()
    title = (args.get("title") or "").strip()
    motivation = (args.get("motivation") or "").strip()
    what_done = (args.get("what_was_done") or "").strip()
    why = (args.get("why_this_approach") or "").strip()
    alternatives = (args.get("alternatives_considered") or "").strip()
    outcome = (args.get("outcome") or "").strip()

    if not title:
        title = f"research-note-{now_date_str()}"

    # filename safe
    slug = re.sub(r"[^a-zA-Z0-9-_]+", "-", title).strip("-").lower()
    filename = f"{now_date_str()}_{slug}.md"
    rel_path = f"20_Research_Phase/{filename}"
    full_path = thesis / rel_path

    content = (
        f"# {title}\n\n"
        f"## Motivation\n{motivation or '- (TBD)'}\n\n"
        f"## What was done\n{what_done or '- (TBD)'}\n\n"
        f"## Why this approach\n{why or '- (TBD)'}\n\n"
        f"## Alternatives considered\n{alternatives or '- (TBD)'}\n\n"
        f"## Outcome\n{outcome or '- (TBD)'}\n"
    )

    approval = args.get("approval")
    if approval == "APPROVE_RESEARCH_PHASE_NOTE":
        write_text(full_path, content)
        return {"proposed_path": str(full_path), "written": True}
    return {"proposed_path": str(full_path), "written": False, "content": content}


# ----------------- C) Consensus & Progress control -----------------
def tool_propose_state_update(args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Return proposed patches (unified diffs) for state/decisions/backlog.
    Does NOT write.
    """
    thesis, _ = get_roots()
    state_dir = thesis / "00_State"

    proposals = args.get("proposals")
    # proposals: [{"file":"state.md","append":"...","rationale":"...","confidence":0.9}, ...]
    # Optional: {"section_title":"Next State (Tentative)","replace_content":"..."} for targeted replace.
    if not isinstance(proposals, list):
        raise ValueError("proposals must be a list")

    def _replace_section(md: str, section_title: str, replace_content: str) -> str:
        lines = md.splitlines()
        heading = f"## {section_title}".strip()
        start = None
        for i, line in enumerate(lines):
            if line.strip() == heading:
                start = i
                break
        if start is None:
            block = [heading, "", replace_content.rstrip()]
            return (md.rstrip() + "\n\n" + "\n".join(block) + "\n") if md.strip() else ("\n".join(block) + "\n")

        end = len(lines)
        for j in range(start + 1, len(lines)):
            if lines[j].startswith("## "):
                end = j
                break
        new_block = [heading, "", replace_content.rstrip()]
        new_lines = lines[:start] + new_block + lines[end:]
        return "\n".join(new_lines).rstrip() + "\n"

    out = []
    for item in proposals:
        target = item.get("file")
        append = (item.get("append") or "").rstrip()
        section_title = (item.get("section_title") or "").strip()
        replace_content = (item.get("replace_content") or "").rstrip()
        rationale = item.get("rationale")
        confidence = item.get("confidence")
        if target not in ("state.md", "decisions.md", "backlog.md"):
            raise ValueError("file must be one of: state.md, decisions.md, backlog.md")

        path = state_dir / target
        old = read_text(path) if path.exists() else ""
        if section_title and replace_content:
            new = _replace_section(old, section_title, replace_content)
        elif append:
            new = old.rstrip() + "\n\n" + append + "\n"
        else:
            new = old

        diff = "\n".join(
            difflib.unified_diff(
                old.splitlines(),
                new.splitlines(),
                fromfile=target,
                tofile=target,
                lineterm="",
            )
        )

        out.append(
            {
                "file": str(path),
                "rationale": rationale,
                "confidence": confidence,
                "diff": diff,
            }
        )

    return {
        "patches": out,
        "note": "Use these diffs for manual approval & application.",
    }


def tool_get_state_next_state(args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Return the 'Next State (Tentative)' section from Thesis/00_State/state.md.
    """
    thesis, _ = get_roots()
    state_path = thesis / "00_State" / "state.md"
    state_md = read_text(state_path) if state_path.exists() else ""
    heading = "## Next State (Tentative)"
    lines = state_md.splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.strip() == heading:
            start = i
            break
    if start is None:
        return {"found": False, "content": "", "note": "Section not found."}
    end = len(lines)
    for j in range(start + 1, len(lines)):
        if lines[j].startswith("## "):
            end = j
            break
    content = "\n".join(lines[start + 1 : end]).strip()
    return {"found": True, "content": content}


# ----------- Codex Cloud Prompt Tools (C) -----------
def tool_generate_codex_cloud_state_check_prompt(args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate a Codex Cloud prompt for senior-researcher state sanity check.
    Reads Thesis/00_State/state.md.
    """
    thesis, _ = get_roots()
    state_path = thesis / "00_State" / "state.md"
    state_md = read_text(state_path) if state_path.exists() else ""
    research_background = args.get("research_background", "")
    what_we_think = args.get("what_we_think", "")
    assumptions = args.get("assumptions", "")
    extra_context = args.get("extra_context", "")
    # mode is reserved, not used
    # Compose the template
    prompt = (
        "ROLE:\n"
        "You are a senior researcher with extensive experience in this field.\n"
        "Your role is NOT to review a paper, but to evaluate whether a research idea or direction is worth further investment.\n\n"
        "GOAL:\n"
        "Assess whether the current research state is worth pursuing further, based on novelty, feasibility, and existing knowledge.\n\n"
        "CONTEXT:\n"
        "Current research state (from state.md):\n"
        "<<<STATE_MD>>>\n\n"
        "Research background:\n"
        "<<<RESEARCH_BACKGROUND>>>\n\n"
        "What we think so far:\n"
        "<<<WHAT_WE_THINK>>>\n\n"
        "ASSUMPTIONS:\n"
        "<<<ASSUMPTIONS>>>\n\n"
        "Extra context:\n"
        "<<<EXTRA_CONTEXT>>>\n\n"
        "TASKS:\n"
        "1. Evaluate whether this research direction is worth pursuing further.\n"
        "2. Check if similar conclusions or solutions are already well-established in existing research.\n"
        "3. Identify what is genuinely unknown or underexplored, if any.\n"
        "4. Assess the expected research payoff versus time/effort cost.\n"
        "5. Decide whether this should move forward into concrete experiments.\n\n"
        "DECISION LOGIC:\n"
        "- If NOT worth pursuing:\n"
        "  - Clearly explain why (e.g., already solved, low novelty, weak impact).\n"
        "- If WORTH pursuing:\n"
        "  - Specify what concrete next steps are needed.\n"
        "  - Propose 1–3 backlog items (experiments, analyses, validations).\n\n"
        "OUTPUT FORMAT:\n"
        "- Verdict: PROCEED / STOP\n"
        "- Rationale (concise but concrete)\n"
        "- Known prior conclusions (if any)\n"
        "- What remains unknown or uncertain\n"
        "- Recommended next steps\n"
        "- Proposed backlog items (clear, actionable)\n\n"
        "CONSTRAINTS:\n"
        "- Be pragmatic and conservative.\n"
        "- Assume limited time and compute.\n"
        "- Optimize for research impact, not curiosity alone.\n"
    )
    prompt = prompt.replace("<<<STATE_MD>>>", state_md)
    prompt = prompt.replace("<<<RESEARCH_BACKGROUND>>>", research_background)
    prompt = prompt.replace("<<<WHAT_WE_THINK>>>", what_we_think)
    prompt = prompt.replace("<<<ASSUMPTIONS>>>", assumptions)
    prompt = prompt.replace("<<<EXTRA_CONTEXT>>>", extra_context)
    return {
        "prompt": prompt,
        "inputs_echo": {
            "research_background": research_background,
            "what_we_think": what_we_think,
            "assumptions": assumptions,
            "extra_context": extra_context,
            "mode": args.get("mode", "senior_researcher"),
        },
    }


def tool_generate_codex_cloud_backlog_exec_prompt(args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate a Codex Cloud prompt to execute a backlog experiment.
    Reads Thesis/00_State/backlog.md only for path reference (does not return content).
    """
    thesis, _ = get_roots()
    backlog_path = thesis / "00_State" / "backlog.md"
    backlog_item = args.get("backlog_item", "")
    if not backlog_item:
        raise ValueError("Missing required argument: backlog_item")
    overall_goal = args.get("overall_goal", "")
    purpose = args.get("purpose", "")
    repo = args.get("repo", "")
    papers = args.get("papers", "")
    metrics = args.get("metrics", "")
    extra_constraints = args.get("extra_constraints", "")
    prompt = (
        "ROLE:\n"
        "You are a research assistant executing backlog items generated from prior research decisions.\n\n"
        "GOAL:\n"
        "Implement and run the specified experiment, then report results clearly for research decision-making.\n\n"
        "BACKLOG ITEM:\n"
        "<<<BACKLOG_ITEM>>>\n\n"
        "RESEARCH CONTEXT:\n"
        "Overall research goal:\n"
        "<<<OVERALL_GOAL>>>\n\n"
        "Purpose of this backlog item:\n"
        "<<<PURPOSE>>>\n\n"
        "REFERENCE MATERIALS:\n"
        "- Repository (URL or snapshot):\n"
        "<<<REPO>>>\n"
        "- Papers or methods:\n"
        "<<<PAPERS>>>\n\n"
        "EXPERIMENT TASK:\n"
        "What to implement:\n"
        "<<<WHAT_TO_IMPLEMENT>>>\n\n"
        "METRICS:\n"
        "<<<METRICS>>>\n\n"
        "DELIVERABLES:\n"
        "1. Implementation summary (what was done).\n"
        "2. How to run the experiment.\n"
        "3. Results (tables / numbers).\n"
        "4. Interpretation of results.\n"
        "5. Limitations and caveats.\n\n"
        "OUTPUT FORMAT:\n"
        "- Summary\n"
        "- Results\n"
        "- Interpretation\n"
        "- Caveats\n\n"
        "CONSTRAINTS:\n"
        "- Minimal implementation.\n"
        "- Clarity over optimization.\n"
        "- Document assumptions explicitly.\n"
        "<<<EXTRA_CONSTRAINTS>>>\n"
    )
    prompt = prompt.replace("<<<BACKLOG_ITEM>>>", backlog_item)
    prompt = prompt.replace("<<<WHAT_TO_IMPLEMENT>>>", backlog_item)
    prompt = prompt.replace("<<<OVERALL_GOAL>>>", overall_goal)
    prompt = prompt.replace("<<<PURPOSE>>>", purpose)
    prompt = prompt.replace("<<<REPO>>>", repo)
    prompt = prompt.replace("<<<PAPERS>>>", papers)
    prompt = prompt.replace("<<<METRICS>>>", metrics)
    prompt = prompt.replace("<<<EXTRA_CONSTRAINTS>>>", extra_constraints)
    return {
        "prompt": prompt,
        "backlog_excerpt": backlog_item,
        "note": "Paste this prompt into Codex Cloud to execute the backlog experiment.",
        "backlog_path": str(backlog_path),
    }


# ----------------- D) Academic-only -----------------
ALLOWED_HOSTS = [
    "ieeexplore.ieee.org",
    "dl.acm.org",
    "link.springer.com",
    "sciencedirect.com",
    "www.sciencedirect.com",
    "onlinelibrary.wiley.com",
    "arxiv.org",
    "www.nature.com",
    "www.science.org",
]


def _host_allowed(url: str) -> bool:
    host = urlparse(url).netloc.lower()
    return any(host == d or host.endswith("." + d) for d in ALLOWED_HOSTS)


def tool_academic_search(args):
    query = (args.get("query") or "").strip()
    max_results = int(args.get("max_results", 5))
    if not query:
        return {"results": []}

    results = []

    # --- 1) arXiv: use arXiv API directly (always allowed) ---
    try:
        arxiv_r = requests.get(
            "http://export.arxiv.org/api/query",
            params={
                "search_query": f"all:{query}",
                "start": 0,
                "max_results": max_results,
            },
            timeout=10,
        )
        if arxiv_r.status_code == 200:
            txt = arxiv_r.text
            entries = txt.split("<entry>")
            for e in entries[1:]:
                # title
                t0 = e.find("<title>")
                t1 = e.find("</title>")
                title = (
                    e[t0 + 7 : t1].strip().replace("\n", " ")
                    if t0 != -1 and t1 != -1
                    else ""
                )

                # link (id)
                i0 = e.find("<id>")
                i1 = e.find("</id>")
                url = e[i0 + 4 : i1].strip() if i0 != -1 and i1 != -1 else ""

                # year from published
                p0 = e.find("<published>")
                p1 = e.find("</published>")
                year = None
                if p0 != -1 and p1 != -1:
                    try:
                        year = int(e[p0 + 11 : p0 + 15])
                    except Exception:
                        year = None

                if title and url:
                    tl = title.lower()

                    # hard relevance filter to avoid "IMU = International Mathematical Union"
                    must_have_foot = "foot" in tl
                    must_have_event = any(
                        k in tl for k in ["contact", "strike", "stance"]
                    )
                    must_have_imu = ("imu" in tl) or ("inertial" in tl)

                    if not (must_have_foot and must_have_event and must_have_imu):
                        continue

                    results.append(
                        {
                            "title": title,
                            "venue": "arXiv",
                            "year": year,
                            "publisher": "arXiv",
                            "url": url,
                            "source_type": "preprint",
                        }
                    )
                if len(results) >= max_results:
                    return {"results": results}
    except Exception:
        pass

    # --- 2) Crossref: filter by publisher (not by URL domain) ---
    allowed_publishers = [
        "IEEE",
        "Association for Computing Machinery",
        "Springer",
        "Elsevier",
        "Wiley",
        "Nature",
        "American Association for the Advancement of Science",
        "AAAS",
        "Springer Nature",
    ]

    def publisher_allowed(publisher: str) -> bool:
        if not publisher:
            return False
        pl = publisher.lower()
        return any(ap.lower() in pl for ap in allowed_publishers)

    try:
        r = requests.get(
            "https://api.crossref.org/works",
            params={"query": query, "rows": max_results * 6},
            timeout=10,
        )
        items = r.json().get("message", {}).get("items", [])

        for it in items:
            title = (it.get("title") or [""])[0]
            venue = (it.get("container-title") or [""])[0]
            year = it.get("issued", {}).get("date-parts", [[None]])[0][0]
            publisher = it.get("publisher", "") or ""
            doi = it.get("DOI")
            url = None

            if doi:
                url = f"https://doi.org/{doi}"
            else:
                url = it.get("URL")

            if not title or not url:
                continue

            if not publisher_allowed(publisher):
                continue

            results.append(
                {
                    "title": title,
                    "venue": venue,
                    "year": year,
                    "publisher": publisher,
                    "url": url,
                    "source_type": "journal_or_conference",
                }
            )

            if len(results) >= max_results:
                break

    except Exception as e:
        return {"results": [], "note": f"Crossref error: {str(e)}"}

    return {"results": results}


def tool_academic_fetch(args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Fetch page text from allowed academic domains only.
    Many publishers block scraping; if blocked, you still get:
    - allowed=true
    - status/error message
    """
    url = (args.get("url") or "").strip()
    if not url:
        raise ValueError("Missing url")
    if not _host_allowed(url) and "arxiv.org" not in url:
        raise ValueError("URL not allowed by whitelist")

    # Fetch with a polite UA
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (MCP academic_fetch; research use)"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read(300_000)
        text = raw.decode("utf-8", errors="replace")
        return {"url": url, "allowed": True, "content_snippet": text[:8000]}
    except Exception as e:
        return {
            "url": url,
            "allowed": True,
            "error": str(e),
            "note": "Publisher may block automated fetch. You can paste the abstract/method text directly for analysis.",
        }


# ----------------- E) Code & Experiments -----------------
def tool_code_read(args: Dict[str, Any]) -> Dict[str, Any]:
    _, ththesis = get_roots()
    rel = args.get("path")
    if not rel:
        raise ValueError("Missing path")
    allowed_roots = ["src", "scripts", "configs", "README.md", "requirements.txt"]
    ok = any(rel == a or rel.startswith(a + "/") for a in allowed_roots)
    if not ok:
        raise ValueError(
            "Path not allowed. Allowed roots: src/, scripts/, configs/, README.md, requirements.txt"
        )
    p = safe_join(ththesis, rel)
    if not p.exists():
        raise FileNotFoundError(f"Not found: {rel}")
    return {"path": rel, "content": read_text(p)}


def tool_code_edit_propose(args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Produce a diff between current content and proposed new_content.
    Does NOT write.
    """
    _, ththesis = get_roots()
    rel = args.get("path")
    new_content = args.get("new_content")
    if not rel or new_content is None:
        raise ValueError("Requires path and new_content")

    allowed_roots = ["src", "scripts", "configs"]
    ok = any(rel.startswith(a + "/") for a in allowed_roots)
    if not ok:
        raise ValueError("Edits only allowed under src/, scripts/, configs/")

    p = safe_join(ththesis, rel)
    old = read_text(p) if p.exists() else ""
    diff = "\n".join(
        difflib.unified_diff(
            old.splitlines(),
            str(new_content).splitlines(),
            fromfile=rel,
            tofile=rel,
            lineterm="",
        )
    )
    return {
        "path": rel,
        "diff": diff,
        "note": "Use code_edit_commit with approval to apply.",
    }


def tool_code_edit_commit(args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Write new_content to a file under THThesis (restricted), but only if approval matches.
    """
    _, ththesis = get_roots()
    approval = args.get("approval")
    if approval != "APPROVE_CODE_EDIT":
        raise ValueError(
            "Missing or invalid approval. Set approval='APPROVE_CODE_EDIT' to commit."
        )
    rel = args.get("path")
    new_content = args.get("new_content")
    if not rel or new_content is None:
        raise ValueError("Requires path and new_content")

    allowed_roots = ["src", "scripts", "configs"]
    ok = any(rel.startswith(a + "/") for a in allowed_roots)
    if not ok:
        raise ValueError("Edits only allowed under src/, scripts/, configs/")

    p = safe_join(ththesis, rel)
    write_text(p, str(new_content))
    return {"written_to": str(p)}


def tool_run_task(args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run whitelisted tasks mapped to THThesis/scripts/*.py
    """
    _, ththesis = get_roots()
    task = args.get("task")
    if not task:
        raise ValueError("Missing task")
    task_map = {
        "train_baseline": "run_pipeline.py",
        "run_pipeline": "run_pipeline.py",
        "evaluate": "evaluate.py",
        "plot_results": "plot_all.py",
        "plot_all": "plot_all.py",
    }
    if task not in task_map:
        raise ValueError(f"Task not allowed. Allowed: {list(task_map.keys())}")

    script = ththesis / "scripts" / task_map[task]
    if not script.exists():
        raise FileNotFoundError(f"Script not found: {script}")

    extra_args = args.get("args") or []
    if not isinstance(extra_args, list):
        raise ValueError("'args' must be array of strings")

    venv_py = ththesis / "venv" / "bin" / "python"
    python_bin = str(venv_py) if venv_py.exists() else sys.executable
    cmd = [python_bin, str(script)] + [str(a) for a in extra_args]
    proc = subprocess.run(
        cmd,
        cwd=str(ththesis),
        capture_output=True,
        text=True,
        timeout=int(args.get("timeout", 900)),
    )
    return {
        "cmd": cmd,
        "returncode": proc.returncode,
        "stdout": proc.stdout[-12000:],
        "stderr": proc.stderr[-12000:],
    }


def tool_summarize_results(args: Dict[str, Any]) -> Dict[str, Any]:
    _, ththesis = get_roots()
    rel = args.get("path", "results")
    p = safe_join(ththesis, rel)
    if not p.exists():
        raise FileNotFoundError(f"Not found: {rel}")

    files = []
    if p.is_dir():
        for child in sorted(p.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True)[
            :40
        ]:
            if child.is_file():
                files.append(
                    {
                        "name": child.name,
                        "size": child.stat().st_size,
                        "mtime": datetime.datetime.fromtimestamp(
                            child.stat().st_mtime
                        ).isoformat(timespec="seconds"),
                    }
                )
    else:
        files.append({"name": p.name, "size": p.stat().st_size})
    return {"path": rel, "files": files}


# ----------------- MCP tools registry -----------------
TOOLS = [
    {
        "name": "load_workspace_state",
        "description": "Read Thesis/00_State/* and Thesis/Directory-Structure.md",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "load_shorthand_rules",
        "description": "Read Thesis/00_State/shorthand.md",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "append_mcp_log",
        "description": "Append to Thesis/90_MCPLogs/YYYY-MM-DD.md",
        "inputSchema": {
            "type": "object",
            "properties": {"date": {"type": "string"}, "content": {"type": "string"}},
            "required": ["content"],
        },
    },
    {
        "name": "append_daily_notes",
        "description": "Append raw draft thoughts to Thesis/DailyNotes.md",
        "inputSchema": {
            "type": "object",
            "properties": {"content": {"type": "string"}},
            "required": ["content"],
        },
    },
    {
        "name": "append_thesis_kanban_conversation",
        "description": "Append an AI conversation entry to Thesis Kanban.md under a lane heading (absolute path allowed)",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "lane": {"type": "string"},
                "title": {"type": "string"},
                "checked": {"type": "boolean"},
                "link": {"type": "string"},
                "notes": {"type": "string"},
                "date": {"type": "string"},
            },
            "required": ["lane", "title"],
        },
    },
    {
        "name": "propose_research_phase_note",
        "description": "Propose (or approved-write) a formal note under Thesis/20_Research_Phase/",
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "motivation": {"type": "string"},
                "what_was_done": {"type": "string"},
                "why_this_approach": {"type": "string"},
                "alternatives_considered": {"type": "string"},
                "outcome": {"type": "string"},
                "approval": {"type": "string"},
            },
        },
    },
    {
        "name": "propose_state_update",
        "description": "Propose patches (diffs) for state/decisions/backlog",
        "inputSchema": {
            "type": "object",
            "properties": {"proposals": {"type": "array"}},
            "required": ["proposals"],
        },
    },
    {
        "name": "get_state_next_state",
        "description": "Return the 'Next State (Tentative)' section from Thesis/00_State/state.md",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "generate_codex_cloud_state_check_prompt",
        "description": "Generate a ready-to-paste Codex Cloud prompt for senior-researcher state sanity check (uses Thesis/00_State/state.md)",
        "inputSchema": {
            "type": "object",
            "properties": {
                "research_background": {"type": "string"},
                "what_we_think": {"type": "string"},
                "assumptions": {"type": "string"},
                "extra_context": {"type": "string"},
            },
        },
    },
    {
        "name": "generate_codex_cloud_backlog_exec_prompt",
        "description": "Generate a ready-to-paste Codex Cloud prompt to execute a backlog experiment",
        "inputSchema": {
            "type": "object",
            "properties": {
                "backlog_item": {"type": "string"},
                "overall_goal": {"type": "string"},
                "purpose": {"type": "string"},
                "repo": {"type": "string"},
                "papers": {"type": "string"},
                "metrics": {"type": "string"},
                "extra_constraints": {"type": "string"},
            },
            "required": ["backlog_item"],
        },
    },
    {
        "name": "academic_search",
        "description": "Search academic sources (IEEE/ACM/Springer/Elsevier/Wiley/arXiv/Nature/Science) via Crossref+arXiv, strict filtering",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "max_results": {"type": "integer"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "academic_fetch",
        "description": "Fetch content from whitelisted academic domains only",
        "inputSchema": {
            "type": "object",
            "properties": {"url": {"type": "string"}},
            "required": ["url"],
        },
    },
    {
        "name": "code_read",
        "description": "Read THThesis files (src/scripts/configs)",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "code_edit_propose",
        "description": "Produce unified diff for a proposed edit (no write)",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "new_content": {"type": "string"},
            },
            "required": ["path", "new_content"],
        },
    },
    {
        "name": "code_edit_commit",
        "description": "Commit an edit (requires approval='APPROVE_CODE_EDIT')",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "new_content": {"type": "string"},
                "approval": {"type": "string"},
            },
            "required": ["path", "new_content", "approval"],
        },
    },
    {
        "name": "run_task",
        "description": "Run whitelisted THThesis/scripts tasks",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {"type": "string"},
                "args": {"type": "array", "items": {"type": "string"}},
                "timeout": {"type": "integer"},
            },
            "required": ["task"],
        },
    },
    {
        "name": "summarize_results",
        "description": "List recent artifacts in THThesis/results",
        "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}},
    },
]


def handle_tools_call(name: str, args: Dict[str, Any]) -> Any:
    if name == "load_workspace_state":
        return tool_load_workspace_state(args)
    if name == "load_shorthand_rules":
        return tool_load_shorthand_rules(args)
    if name == "append_mcp_log":
        return tool_append_mcp_log(args)
    if name == "append_daily_notes":
        return tool_append_daily_notes(args)
    if name == "append_thesis_kanban_conversation":
        return tool_append_thesis_kanban_conversation(args)
    if name == "propose_research_phase_note":
        return tool_propose_research_phase_note(args)
    if name == "propose_state_update":
        return tool_propose_state_update(args)
    if name == "get_state_next_state":
        return tool_get_state_next_state(args)
    if name == "generate_codex_cloud_state_check_prompt":
        return tool_generate_codex_cloud_state_check_prompt(args)
    if name == "generate_codex_cloud_backlog_exec_prompt":
        return tool_generate_codex_cloud_backlog_exec_prompt(args)
    if name == "academic_search":
        return tool_academic_search(args)
    if name == "academic_fetch":
        return tool_academic_fetch(args)
    if name == "code_read":
        return tool_code_read(args)
    if name == "code_edit_propose":
        return tool_code_edit_propose(args)
    if name == "code_edit_commit":
        return tool_code_edit_commit(args)
    if name == "run_task":
        return tool_run_task(args)
    if name == "summarize_results":
        return tool_summarize_results(args)
    raise ValueError(f"Unknown tool: {name}")


def main():
    # Redirect stderr to a log file to avoid polluting JSON-RPC streams.
    try:
        base = os.environ.get("MCP_THTHESIS_DIR") or os.getcwd()
        log_path = pathlib.Path(base) / ".codex" / "mcp_server.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        sys.stderr = open(log_path, "a", encoding="utf-8")
    except Exception:
        pass
    while True:
        msg = read_json_line()
        if msg is None:
            continue
        try:
            method = msg.get("method")
            id_ = msg.get("id")
            params = msg.get("params") or {}
            is_notification = id_ is None

            if method == "initialize":
                result = {
                    "protocolVersion": PROTOCOL_VERSION,
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                    "capabilities": {"tools": {}},
                }
                write_json(rpc_result(id_, result))

            elif method in ("initialized", "notifications/initialized"):
                # Notification per MCP handshake; no response expected.
                if not is_notification:
                    write_json(rpc_result(id_, {"ok": True}))

            elif method == "tools/list":
                write_json(rpc_result(id_, {"tools": TOOLS}))

            elif method == "tools/call":
                name = params.get("name")
                args = params.get("arguments") or {}
                res = handle_tools_call(name, args)
                write_json(
                    rpc_result(
                        id_,
                        {
                            "content": [
                                {
                                    "type": "text",
                                    "text": json.dumps(res, ensure_ascii=False),
                                }
                            ]
                        },
                    )
                )

            elif method in ("shutdown", "exit"):
                if not is_notification:
                    write_json(rpc_result(id_, {"ok": True}))
                if method == "exit":
                    break

            else:
                if not is_notification:
                    write_json(rpc_error(id_, -32601, f"Method not found: {method}"))

        except Exception as e:
            _eprint("Error:", str(e))
            _eprint(traceback.format_exc())
            if msg.get("id") is not None:
                write_json(
                    rpc_error(msg.get("id"), -32000, "Server error", {"exception": str(e)})
                )


if __name__ == "__main__":
    main()
