"""Helpers shared by the scripts in ``utils/`` (profile loading, failure classification).

Scripts are run as ``python utils/<script>.py`` from the repository root, so this module is
importable as ``_common``.
"""

from __future__ import annotations

import re


def load_profile_from_config(cluster: str | None = None):
    """Load the AiiDA profile named in config.toml (``aiida_profile``), else the default profile.

    Returns the loaded :class:`ProjectConfig` (with the ``[clusters.<name>]`` section applied).
    """
    from aiida import load_profile

    from aiida_gw.core.config import load_config

    config = load_config(cluster=cluster)
    load_profile(config.aiida_profile, allow_switch=True)
    return config


def last_calcjob(workchain):
    """Most recent CalcJobNode called (directly or indirectly) by *workchain*, or None."""
    from aiida.orm import CalcJobNode

    calcs = [n for n in workchain.called_descendants if isinstance(n, CalcJobNode)]
    return max(calcs, key=lambda c: c.ctime) if calcs else None


def retrieved_text(calc, name: str) -> str:
    """Content of file *name* in the retrieved folder of *calc* ('' if missing)."""
    if calc is None:
        return ""
    for link in calc.base.links.get_outgoing().all():
        if link.link_label != "retrieved":
            continue
        try:
            content = link.node.base.repository.get_object_content(name)
        except Exception:  # noqa: BLE001 - file absent in this folder
            continue
        return content.decode("utf-8", "replace") if isinstance(content, bytes) else content
    return ""


def sacct_info(calc) -> dict:
    """Main-job row of the SLURM accounting stored by AiiDA (State, Elapsed, Timelimit, MaxRSS, ...)."""
    if calc is None:
        return {}
    info = calc.get_detailed_job_info() or {}
    lines = [line for line in (info.get("stdout") or "").splitlines() if line.strip()]
    if len(lines) < 2:
        return {}
    header = lines[0].split("|")
    rows = [dict(zip(header, line.split("|"))) for line in lines[1:]]
    main = dict(rows[0])

    def _gb(value: str) -> float:
        if not value:
            return 0.0
        factor = {"K": 1e-6, "M": 1e-3, "G": 1.0, "T": 1e3}.get(value[-1].upper())
        try:
            return float(value[:-1]) * factor if factor else float(value) * 1e-9
        except ValueError:
            return 0.0

    peak = max((_gb(r.get("MaxRSS", "")) for r in rows), default=0.0)
    main["MaxRSS_GB"] = round(peak, 1) if peak else None
    return main


FAILURE_REASONS = ("running", "ok", "no_output", "oom", "timeout", "scf", "other")


def classify(workchain) -> str:
    """Why a GwWorkChain did not finish ok.

    ``running``   not terminated yet
    ``ok``        finished with exit status 0
    ``no_output`` the CP2K job left no ``aiida.out`` (killed before it started: outage, scancel)
    ``oom``       killed by the scheduler for exceeding its memory
    ``timeout``   killed at the walltime limit
    ``scf``       CP2K stopped because the SCF did not converge (calcjob exit 450)
    ``other``     anything else (CP2K abort, input error, ...)
    """
    if not workchain.is_terminated:
        return "running"
    if workchain.is_finished_ok:
        return "ok"
    calc = last_calcjob(workchain)
    if calc is None:
        return "no_output"
    if calc.exit_status == 450:
        return "scf"
    acct = sacct_info(calc)
    state = (acct.get("State") or "").upper()
    text = " ".join(
        retrieved_text(calc, name)[-20000:] for name in ("_scheduler-stderr.txt", "_scheduler-stdout.txt", "aiida.out")
    )
    if "OUT_OF_MEMORY" in state or re.search(r"out of memory|oom-kill|oom_kill", text, re.I):
        return "oom"
    if "TIMEOUT" in state or re.search(r"due to time limit|time limit", text, re.I):
        return "timeout"
    if not retrieved_text(calc, "aiida.out"):
        return "no_output"
    return "other"
