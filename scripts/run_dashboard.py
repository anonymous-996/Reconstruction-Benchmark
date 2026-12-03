#!/usr/bin/env python3
"""Live terminal dashboard for the six AI-Professor research runs.

Progress is read directly from each run's ``logs/<run_id>/audit.jsonl`` file
rather than the HTTP API: during the reference-resolving phase the servers'
event loop is blocked for long stretches and the API stalls, whereas the
audit log is appended in real time and reading it adds no load to the servers.

For each run we surface:
  * liveness      -- seconds since the last audit event was written
  * status        -- running / completed / failed / stalled (heuristic)
  * paper X/Y     -- durable checkpoint (completed/total papers); append-pass
                     activity stays in PHASE, not overall PCT
  * message       -- latest human-readable progress line

Runs whose newest complete audit event is ``run_completed`` or
``run_cancelled`` are omitted from the table so finished work stays out of
the way.

Usage:
    python scripts/run_dashboard.py [--interval SECONDS] [--once]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = os.path.join(REPO, "logs")
_CATEGORIES = (
    "generation/default",
    "generation/hindsight",
    "generation/x",
    "reconstruction/default",
    "reconstruction/multi_agent",
)


def run_dir(run_id: str) -> str:
    """Resolve categorized or legacy flat run directory."""
    legacy = os.path.join(LOGS, run_id)
    if os.path.isdir(legacy):
        return legacy
    for category in _CATEGORIES:
        candidate = os.path.join(LOGS, category, run_id)
        if os.path.isdir(candidate):
            return candidate
    return legacy

# session name -> run_id (owning port kept for display only)
TARGETS: list[tuple[str, int, str]] = [
    ("prof", 8000, "20260722T140635Z-0da601"),
    ("chem", 8001, "20260724T051509Z-67896d"),
    ("phys", 8888, "20260722T153333Z-39b51a"),
    # mate Materials MA finished @120; omit from live board
    # ("mate", 8002, "20260724T151931Z-bf537f"),
    ("med", 8003, "20260724T151938Z-143c87"),
    ("astro", 8004, "20260724T151940Z-634eef"),
]

# how far back to read from the end of each (possibly huge) audit.jsonl
TAIL_BYTES = 1_500_000
# bytes to read on the first sighting of a run when seeding append-pass progress;
# thereafter we only read newly-appended bytes, so this one-off cost is bounded
PASS_SEED_BYTES = 16_000_000
# Liveness thresholds (seconds since newest audit event).
#   <= SLOW_SECS            -> running (green)
#   SLOW_SECS..STALE_SECS   -> slow    (amber): legit long phases such as
#                              reference resolution can idle 20-113 min, so this
#                              is a warning, not an alarm, to avoid false positives
#   >  STALE_SECS           -> stalled (red): very likely dead / needs attention
SLOW_SECS = 300
STALE_SECS = 5400
TERMINAL = {"run_completed", "run_failed", "run_cancelled"}
FINISHED = {"run_completed", "run_cancelled"}

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
CYAN = "\033[36m"
GREY = "\033[90m"
CLEAR = "\033[2J\033[H"
HIDE_CUR = "\033[?25l"
SHOW_CUR = "\033[?25h"


def tail_lines(path: str, nbytes: int) -> list[str]:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            start = max(0, size - nbytes)
            f.seek(start)
            data = f.read()
    except FileNotFoundError:
        return []
    text = data.decode("utf-8", "replace")
    lines = text.splitlines()
    if start > 0 and lines:
        lines = lines[1:]  # drop the partial first line
    return lines


# run_id -> (checkpoint mtime, (completed, total) | None); avoids re-parsing the
# (up to ~30 MB) checkpoint on every 2 s refresh, since it only changes per paper.
_CKPT_CACHE: dict[str, tuple[float, tuple[int, int] | None]] = {}
# run_id -> (mtime, size, timestamp, event_type); cheap hide for finished runs.
_LAST_EVENT_CACHE: dict[str, tuple[float, int, str | None, str | None]] = {}


_TS_RE = re.compile(rb'"timestamp"\s*:\s*"([^"]+)"')
_ET_RE = re.compile(rb'"event_type"\s*:\s*"([^"]+)"')


def _last_line_prefix(path: str, nbytes: int = 4096) -> bytes:
    """Return the first ``nbytes`` of the newest newline-terminated audit line.

    Multi-agent ``benchmark_completed`` events can be 100MB+; callers only need
    the object header (timestamp / event_type), not a full ``json.loads``.
    """
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            if size <= 0:
                return b""
            # Walk back to the start of the last complete line.
            pos = size
            # Ignore a trailing empty line after the final newline.
            f.seek(max(0, size - 1))
            if f.read(1) == b"\n":
                pos = size - 1
            scan = 0
            start = 0
            while pos > 0:
                step = min(1_048_576, pos)
                pos -= step
                f.seek(pos)
                chunk = f.read(step)
                nl = chunk.rfind(b"\n")
                if nl >= 0:
                    start = pos + nl + 1
                    break
                scan += step
                if scan >= 256_000_000:
                    start = 0
                    break
            f.seek(start)
            return f.read(nbytes)
    except OSError:
        return b""


def last_event_header(run_id: str) -> tuple[str | None, str | None]:
    """``(timestamp, event_type)`` from the newest audit line header."""
    path = os.path.join(run_dir(run_id), "audit.jsonl")
    try:
        st = os.stat(path)
    except OSError:
        return None, None
    cached = _LAST_EVENT_CACHE.get(run_id)
    if cached and cached[0] == st.st_mtime and cached[1] == st.st_size:
        return cached[2], cached[3]
    prefix = _last_line_prefix(path)
    ts = et = None
    m_ts = _TS_RE.search(prefix)
    m_et = _ET_RE.search(prefix)
    if m_ts:
        ts = m_ts.group(1).decode("utf-8", "replace")
    if m_et:
        et = m_et.group(1).decode("utf-8", "replace")
    _LAST_EVENT_CACHE[run_id] = (st.st_mtime, st.st_size, ts, et)
    return ts, et


def last_audit_event_type(run_id: str) -> str | None:
    """Newest audit ``event_type`` (works even when the last line is multi-MB)."""
    _ts, event_type = last_event_header(run_id)
    return event_type


def is_run_finished(run_id: str) -> bool:
    """True when the run has reached a terminal completed/cancelled state."""
    return last_audit_event_type(run_id) in FINISHED


def checkpoint_progress(run_id: str) -> tuple[int, int] | None:
    """(completed_papers, total_papers) from the benchmark checkpoint.

    The reference-resolving ``pipeline_progress`` events are only emitted while a
    paper is starting, so on long-running benchmarks the newest one can fall
    outside the audit-log tail window we read.  The checkpoint records the same
    progress durably (``benchmark_completed_results`` + ``benchmark_remaining_seeds``)
    and is cached by mtime to keep the dashboard's disk load negligible.
    """
    path = os.path.join(run_dir(run_id), "checkpoint.json")
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return None
    cached = _CKPT_CACHE.get(run_id)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    result: tuple[int, int] | None = None
    data = None
    for attempt in range(3):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            break
        except (OSError, json.JSONDecodeError):
            # checkpoint.json can be 100MB+ and was historically rewritten
            # non-atomically; a refresh may catch a partial write.
            if attempt < 2:
                time.sleep(0.05)
                continue
            if cached is not None and cached[1] is not None:
                return cached[1]
            data = None
    if isinstance(data, dict) and isinstance(
        data.get("benchmark_completed_results"), list
    ):
        done = len(data["benchmark_completed_results"])
        remaining = data.get("benchmark_remaining_seeds")
        total = done + (len(remaining) if isinstance(remaining, list) else 0)
        if total > 0:
            result = (done, total)
    if result is None:
        # Lightweight fallback: remaining seeds live near EOF; seed_query near SOF.
        result = _checkpoint_progress_lightweight(path)
    if result is None and cached is not None and cached[1] is not None:
        return cached[1]
    _CKPT_CACHE[run_id] = (mtime, result)
    return result


def _checkpoint_progress_lightweight(path: str) -> tuple[int, int] | None:
    """Best-effort (done, total) without a full JSON parse of a huge checkpoint."""
    try:
        with open(path, "rb") as f:
            head = f.read(512_000)
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 512_000))
            tail = f.read()
    except OSError:
        return None
    head_txt = head.decode("utf-8", "replace")
    tail_txt = tail.decode("utf-8", "replace")
    rem_match = re.search(
        r'"benchmark_remaining_seeds"\s*:\s*(\[(?:.|\n]*?)\])\s*,',
        tail_txt,
    )
    if rem_match is None:
        rem_match = re.search(
            r'"benchmark_remaining_seeds"\s*:\s*(\[(?:.|\n]*?)\])\s*\}',
            tail_txt,
        )
    if rem_match is None:
        return None
    try:
        remaining = json.loads(rem_match.group(1))
    except json.JSONDecodeError:
        return None
    if not isinstance(remaining, list):
        return None
    seed_match = re.search(r'"seed_query"\s*:\s*"((?:\\.|[^"\\])*)"', head_txt)
    if seed_match is None:
        return None
    try:
        seed_query = json.loads(f'"{seed_match.group(1)}"')
    except json.JSONDecodeError:
        return None
    total = len([line for line in str(seed_query).splitlines() if line.strip()])
    if total <= 0:
        return None
    done = max(0, total - len(remaining))
    return (done, total)


def sidecar_progress(run_id: str) -> tuple[int, int] | None:
    """(completed, total) for benchmark runs that keep no checkpoint (e.g. astro).

    ``total`` is the seed count from ``seed_csv/*.csv`` and ``completed`` is the
    largest ``(N Papers)`` bucket in the cumulative-results header (accepting both
    ASCII and full-width parentheses).  Both files are tiny, so this stays cheap.
    """
    rundir = run_dir(run_id)
    total = 0
    seed_dir = os.path.join(rundir, "seed_csv")
    try:
        for name in os.listdir(seed_dir):
            if not name.endswith(".csv"):
                continue
            with open(os.path.join(seed_dir, name), encoding="utf-8", errors="replace") as f:
                rows = max(0, sum(1 for _ in f) - 1)
            total = max(total, rows)
    except OSError:
        pass
    done = 0
    csv_path = os.path.join(rundir, "reconstruction_benchmark_results_cumulative.csv")
    try:
        with open(csv_path, encoding="utf-8", errors="replace") as f:
            header = f.readline()
        nums = re.findall(r"[（(]\s*(\d+)\s*Papers", header)
        if nums:
            done = max(int(n) for n in nums)
    except OSError:
        pass
    if done and total:
        return (min(done, total), total)
    if done:
        return (done, done)
    return None


def job_summary_total_papers(run_id: str) -> int | None:
    """Completed-paper count from ``job_summary.json`` (append universe size)."""
    path = os.path.join(run_dir(run_id), "job_summary.json")
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            head = f.read(1_000_000)
    except OSError:
        return None
    match = re.search(
        r'"benchmark_summary"\s*:\s*\{.{0,4000}?"total_papers"\s*:\s*(\d+)',
        head,
        re.DOTALL,
    )
    if match:
        value = int(match.group(1))
        return value if value > 0 else None
    match = re.search(r'"total_papers"\s*:\s*(\d+)', head)
    if match:
        value = int(match.group(1))
        return value if value > 0 else None
    return None


# ---------------------------------------------------------------------------
# Append-pass progress (stateful, incremental tail).
#
# Once a run finishes resolving references it stops emitting pipeline_progress
# and instead re-judges every paper for a newly appended idea/judge model.  The
# only real-time signal of *that* pass is the reconstruction_judged stream, and
# a single pass can span tens of MB (the trailing benchmark_completed event
# alone can be 30+ MB), so re-scanning every 2 s refresh is far too heavy.
#
# We instead keep a per-run cursor into audit.jsonl and, each refresh, read only
# the bytes appended since last time -- counting the distinct seed papers judged
# in the current pass and resetting that set whenever a pass boundary
# (benchmark_completed / run_completed / run_started) goes by.  Cost per refresh
# is O(new bytes) ~= a few KB.
# ---------------------------------------------------------------------------

# reset the current-pass paper set when one of these event types streams past
_PASS_BOUNDARIES = {
    "benchmark_completed",
    "run_completed",
    "run_started",
    "run_continued",
}
# run_id -> {ino, off, partial, titles, pass_total, complete}
_PASS_STATE: dict[str, dict] = {}


def _pass_consume(state: dict, chunk: bytes) -> None:
    """Feed newly-read bytes into the tracker, updating titles/boundaries."""
    buf = state["partial"] + chunk
    lines = buf.split(b"\n")
    state["partial"] = lines.pop()  # trailing (possibly incomplete) line
    for raw in lines:
        if not raw.strip():
            continue
        # cheap pre-filter to skip parsing the vast majority of huge judged lines
        # only when they can't carry a field we care about
        try:
            d = json.loads(raw)
        except Exception:
            continue
        et = d.get("event_type")
        if et in _PASS_BOUNDARIES:
            state["titles"] = set()
            state["proposers"] = set()
            state["judges"] = set()
            state["last_title"] = None
            state["complete"] = et == "benchmark_completed"
            payload = d.get("payload") or {}
            total = payload.get("total_papers")
            if et == "run_continued":
                # A continue starts a new paper pass; drop the previous
                # benchmark_completed total (often a tiny append, e.g. 2)
                # so X/Y can fall back to checkpoint / pipeline_progress.
                state["pass_total"] = (
                    total if isinstance(total, int) and total > 0 else None
                )
                state["appended_model"] = None
            elif isinstance(total, int) and total > 0:
                state["pass_total"] = total
            if et != "run_continued":
                appended = payload.get("appended_proposer_model_id")
                state["appended_model"] = (
                    f"+idea {appended}" if appended else None
                )
            continue
        if et == "reconstruction_judged":
            state["complete"] = False
            payload = d.get("payload") or {}
            title = payload.get("seed_paper_title")
            if title:
                state["titles"].add(title)
                state["last_title"] = title
            prop = payload.get("proposer_model_id")
            if prop:
                state["proposers"].add(prop)
            judge = payload.get("judge_model_id")
            if judge:
                state["judges"].add(judge)


def append_pass_progress(run_id: str) -> tuple[int, int, bool] | None:
    """(done, total, complete) for the current append/re-judge pass, or None.

    ``done``     = distinct seed papers judged since the last pass boundary
    ``total``    = papers in the pass (from benchmark_completed, else checkpoint/sidecar)
    ``complete`` = the newest event is benchmark_completed (pass just finished)
    """
    path = os.path.join(run_dir(run_id), "audit.jsonl")
    try:
        st = os.stat(path)
    except OSError:
        return None
    state = _PASS_STATE.get(run_id)
    reseed = (
        state is None
        or state.get("ino") != st.st_ino
        or state.get("off", 0) > st.st_size
    )
    if reseed:
        state = {
            "ino": st.st_ino,
            "off": max(0, st.st_size - PASS_SEED_BYTES),
            "partial": b"",
            "titles": set(),
            "proposers": set(),
            "judges": set(),
            "last_title": None,
            "pass_total": None,
            "complete": False,
        }
        _PASS_STATE[run_id] = state
        try:
            with open(path, "rb") as f:
                f.seek(state["off"])
                chunk = f.read()
        except OSError:
            return None
        if state["off"] > 0:
            # drop the partial first line of the seed window
            nl = chunk.find(b"\n")
            chunk = chunk[nl + 1 :] if nl >= 0 else b""
        state["off"] = st.st_size
        _pass_consume(state, chunk)
    elif st.st_size > state["off"]:
        try:
            with open(path, "rb") as f:
                f.seek(state["off"])
                chunk = f.read()
        except OSError:
            return None
        state["off"] = st.st_size
        _pass_consume(state, chunk)

    total = state["pass_total"]
    if not total:
        # Prefer checkpoint/sidecar denominator (done+remaining). job_summary
        # total_papers can lag after a continue (e.g. 115 while ckpt is 121).
        prog = checkpoint_progress(run_id) or sidecar_progress(run_id)
        if prog:
            total = prog[1]
        if not total:
            total = job_summary_total_papers(run_id)
        if total:
            state["pass_total"] = total
    if not total:
        return None
    if state["complete"]:
        return (total, total, True)
    done = min(len(state["titles"]), total)
    return (done, total, False)


def pass_label(run_id: str) -> str:
    """Human-readable description of the current append pass (model + paper)."""
    state = _PASS_STATE.get(run_id)
    if not state:
        return ""
    if state.get("complete") and state.get("appended_model"):
        return f"{state['appended_model']} \u2713"
    proposers = state.get("proposers") or set()
    judges = state.get("judges") or set()
    # The appended dimension is the one that stays constant across the pass:
    # a single new idea model (many judges) or a single new judge (many proposers).
    if len(proposers) == 1 and len(judges) >= 1:
        target = f"+idea {next(iter(proposers))}"
    elif len(judges) == 1 and len(proposers) > 1:
        target = f"+judge {next(iter(judges))}"
    else:
        target = "append"
    last = state.get("last_title")
    return f"{target}: {last}" if last else target


def checkpoint_proposer_count(run_id: str) -> int | None:
    """Read the active proposer count from the checkpoint's small header."""
    path = os.path.join(run_dir(run_id), "checkpoint.json")
    try:
        with open(path, encoding="utf-8") as f:
            prefix = f.read(262_144)
    except (FileNotFoundError, OSError):
        return None
    match = re.search(r'"proposer_order"\s*:\s*(\[[^\]]*\])', prefix, re.DOTALL)
    if match is None:
        return None
    try:
        proposer_order = json.loads(match.group(1))
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(proposer_order, list):
        return None
    proposers = {
        str(item).strip()
        for item in proposer_order
        if str(item or "").strip()
    }
    return len(proposers) or None


def read_run(run_id: str) -> dict:
    path = os.path.join(run_dir(run_id), "audit.jsonl")
    if not os.path.exists(path):
        return {"ok": False, "error": "no audit.jsonl"}
    lines = tail_lines(path, TAIL_BYTES)
    last_ts = None
    last_type = None
    last_pp = None
    # intra-paper activity since the current paper started (last pipeline_progress
    # that carries a paper_index): shows the counter is moving even between paper flips
    judged_in_paper = 0
    hyps_in_paper = 0
    proposer_count = checkpoint_proposer_count(run_id)
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        et = d.get("event_type")
        payload = d.get("payload") or {}
        last_ts = d.get("timestamp") or last_ts
        last_type = et or last_type
        proposer_order = payload.get("proposer_order")
        if isinstance(proposer_order, list) and proposer_order:
            proposer_count = len(
                {
                    str(item).strip()
                    for item in proposer_order
                    if str(item or "").strip()
                }
            )
        per_model = payload.get("per_model")
        if et == "benchmark_completed" and isinstance(per_model, list) and per_model:
            proposer_count = len(
                {
                    str(item.get("proposer_model_id") or item.get("proposer") or "").strip()
                    for item in per_model
                    if isinstance(item, dict)
                    and str(item.get("proposer_model_id") or item.get("proposer") or "").strip()
                }
            )
        if et == "pipeline_progress":
            last_pp = payload
            if payload.get("paper_index"):
                judged_in_paper = 0
                hyps_in_paper = 0
        elif et == "reconstruction_judged":
            judged_in_paper += 1
        elif et == "hypotheses_generated":
            hyps_in_paper += 1
    if last_ts is None:
        # Newest event may be a multi-MB JSON line outside TAIL_BYTES; recover
        # just the header fields so the dashboard does not flash NO DATA.
        header_ts, header_et = last_event_header(run_id)
        if header_ts is None:
            return {"ok": False, "error": "empty tail"}
        last_ts = header_ts
        last_type = header_et or last_type

    # Overall paper progress for X/Y + PCT: prefer durable checkpoint so the
    # columns mean completed/total papers (e.g. 18/109), not the current
    # append/re-judge pass (which previously showed misleading 1/1 100%).
    prog = checkpoint_progress(run_id) or sidecar_progress(run_id)
    cur = tot = None
    if prog:
        cur, tot = prog

    pass_mode = False
    pass_cur = pass_tot = None
    ap = append_pass_progress(run_id)
    pp_live = (
        last_type == "pipeline_progress"
        and last_pp
        and last_pp.get("paper_index")
        and last_pp.get("paper_total")
    )
    if ap:
        pass_cur, pass_tot, _complete = ap
        pass_mode = True
    # Fallback only when checkpoint/sidecar are missing (very early in a run).
    # Prefer pipeline_progress totals over append-pass counters: after a
    # continue the stale append total (e.g. 2) must not mask the real
    # benchmark size (e.g. 109).
    if cur is None or tot is None:
        if pp_live:
            cur, tot = last_pp["paper_index"], last_pp["paper_total"]
        elif last_pp and last_pp.get("paper_index") and last_pp.get("paper_total"):
            cur, tot = last_pp["paper_index"], last_pp["paper_total"]
        elif ap:
            cur, tot = pass_cur, pass_tot
    # If append-pass total is clearly a tiny stale slice vs live paper_total,
    # prefer the live benchmark denominator for the overall X/Y columns.
    if (
        last_pp
        and last_pp.get("paper_total")
        and tot is not None
        and int(last_pp["paper_total"]) > int(tot)
        and pass_mode
    ):
        cur = last_pp.get("paper_index") or cur
        tot = last_pp["paper_total"]
        pass_mode = False

    phase = {
        "pipeline_progress": "resolving refs",
        "references_resolved": "refs done",
        "ground_truth_extracted": "ground truth",
        "hypotheses_generated": "hypotheses",
        "reconstruction_judged": "judging",
        "run_continued": "resuming",
        "run_started": "starting",
    }.get(last_type, last_type or "")

    try:
        ts = datetime.fromisoformat(last_ts)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        age = (datetime.now(timezone.utc) - ts).total_seconds()
    except Exception:
        age = None

    if last_type in TERMINAL:
        status = last_type.replace("run_", "")
    elif age is None:
        status = "stalled"
    elif age <= SLOW_SECS:
        status = "running"
    elif age <= STALE_SECS:
        status = "slow"
    else:
        status = "stalled"

    return {
        "ok": True,
        "status": status,
        "age": age,
        "last_type": last_type,
        "phase": phase,
        "judged_in_paper": judged_in_paper,
        "hyps_in_paper": hyps_in_paper,
        "proposer_count": proposer_count,
        "pp": last_pp,
        "cur": cur,
        "tot": tot,
        "pass_mode": pass_mode,
        "pass_cur": pass_cur,
        "pass_tot": pass_tot,
        "pass_label": pass_label(run_id) if pass_mode else "",
        "mtime": os.path.getmtime(path),
    }


def status_color(status: str) -> str:
    return {
        "running": GREEN,
        "slow": YELLOW,
        "completed": GREEN,
        "failed": RED,
        "cancelled": GREY,
        "stalled": RED,
    }.get(status, GREY)


def bar(cur, total, width: int = 20) -> str:
    if cur is None or not total or total <= 0:
        return DIM + "·" * width + RESET
    frac = max(0.0, min(1.0, float(cur) / float(total)))
    filled = int(round(frac * width))
    return GREEN + "█" * filled + GREY + "░" * (width - filled) + RESET


def fmt_age(age) -> str:
    if age is None:
        return "?"
    age = int(age)
    if age < 60:
        return f"{age}s"
    if age < 3600:
        return f"{age // 60}m{age % 60:02d}s"
    return f"{age // 3600}h{(age % 3600) // 60:02d}m"


def short(msg: str, n: int) -> str:
    msg = re.sub(r"\s+", " ", msg or "").strip()
    return msg if len(msg) <= n else msg[: n - 1] + "…"


def render(rows: list[dict], *, hidden: int = 0) -> str:
    width = shutil.get_terminal_size((130, 40)).columns
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    out = [
        f"{CLEAR}{BOLD}{CYAN}AI-Professor · Research Run Dashboard{RESET}"
        f"   {DIM}refreshed {now} (source: audit.jsonl){RESET}",
        "",
        f"{BOLD}{'SESS':<6}{'PORT':<6}{'RUN':<9}{'STATUS':<9}{'LAST':<8}"
        f"{'PROGRESS':<24}{'X/Y':<9}{'PCT':<6}{'PHASE (this paper)':<20}{'SEED'}{RESET}",
        GREY + "-" * min(width, 140) + RESET,
    ]
    if not rows:
        out.append(
            f"{DIM}No active runs — all monitored sessions are completed "
            f"({hidden} hidden).{RESET}"
        )
    running = slow = done = bad = 0
    for r in rows:
        name, port, rid = r["name"], r["port"], r["run_id"]
        rid_short = rid.split("-")[-1]
        d = r["data"]
        if not d["ok"]:
            bad += 1
            out.append(
                f"{name:<6}{port:<6}{rid_short:<9}{RED}{'NO DATA':<9}{RESET}"
                f"{'-':<8}{DIM}{'·'*20}{RESET}    {'-':<9}{'-':<6}{RED}{d['error']}{RESET}"
            )
            continue
        status = d["status"]
        if status == "running":
            running += 1
        elif status == "slow":
            slow += 1
        elif status == "completed":
            done += 1
        else:
            bad += 1
        pp = d.get("pp") or {}
        cur, tot = d.get("cur"), d.get("tot")
        pct = (
            f"{int(100 * cur / tot)}%"
            if tot and cur is not None and tot > 0
            else "-"
        )
        xy = f"{cur}/{tot}" if tot and cur is not None else "-"
        seed = (
            (d.get("pass_label") if d.get("pass_mode") else None)
            or pp.get("seed_paper_ref")
            or pp.get("message")
            or f"[{d.get('last_type')}]"
        )
        sc = status_color(status)
        age = d["age"] if d["age"] is not None else 1e9
        agec = GREEN if age <= SLOW_SECS else (YELLOW if age <= STALE_SECS else RED)
        # intra-paper phase + activity counters so it visibly moves between flips
        phase = d.get("phase") or ""
        j = d.get("judged_in_paper") or 0
        h = d.get("hyps_in_paper") or 0
        pass_cur, pass_tot = d.get("pass_cur"), d.get("pass_tot")
        if (
            d.get("pass_mode")
            and pass_cur is not None
            and pass_tot
            and pass_cur >= pass_tot
        ):
            phase_disp = "appended \u2713"
        elif d.get("pass_mode") and phase == "judging":
            phase_disp = f"appending {j}\u2713"
        elif phase == "judging":
            phase_disp = f"judging {j}\u2713"
        elif phase == "hypotheses":
            proposer_count = d.get("proposer_count")
            phase_disp = f"hypotheses {h}/{proposer_count or '?'}"
        elif j or h:
            phase_disp = f"{phase} ({h}h {j}j)"
        else:
            phase_disp = phase
        out.append(
            f"{name:<6}{port:<6}{rid_short:<9}{sc}{status:<9}{RESET}"
            f"{agec}{fmt_age(d['age']):<8}{RESET}{bar(cur, tot)}  "
            f"{xy:<9}{pct:<6}{CYAN}{phase_disp:<20}{RESET}{short(seed, max(12, width - 110))}"
        )
    out.append(GREY + "-" * min(width, 140) + RESET)
    hidden_note = (
        f"  {DIM}hidden={hidden} (finished){RESET}" if hidden else ""
    )
    out.append(
        f"{DIM}totals:{RESET} {GREEN}running={running}{RESET}  "
        f"{YELLOW}slow={slow}{RESET}  {GREEN}completed={done}{RESET}  "
        f"{RED}stalled/other={bad}{RESET}{hidden_note}"
        f"   {DIM}slow>{SLOW_SECS//60}m · stalled>{STALE_SECS//60}m · Ctrl-C to quit{RESET}"
    )
    return "\n".join(out)


def poll_once() -> tuple[list[dict], int]:
    rows: list[dict] = []
    hidden = 0
    for name, port, run_id in TARGETS:
        if is_run_finished(run_id):
            hidden += 1
            continue
        rows.append(
            {"name": name, "port": port, "run_id": run_id, "data": read_run(run_id)}
        )
    return rows, hidden


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--interval", type=float, default=2.0, help="refresh seconds")
    ap.add_argument("--once", action="store_true", help="print once and exit")
    args = ap.parse_args()

    if args.once:
        rows, hidden = poll_once()
        print(render(rows, hidden=hidden))
        return 0

    sys.stdout.write(HIDE_CUR)
    try:
        while True:
            rows, hidden = poll_once()
            sys.stdout.write(render(rows, hidden=hidden) + "\n")
            sys.stdout.flush()
            time.sleep(args.interval)
    except KeyboardInterrupt:
        return 0
    finally:
        sys.stdout.write(SHOW_CUR)
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
