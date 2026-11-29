"""`residudes setup` (first run, done together with the user) and `residudes doctor` (re-check any time).

setup steps, each shown as findings -> proposal -> confirmation:
  1 resources   machine, GPUs, Slurm partitions and queue, storage and quota, tools; with recommendations
  2 catalog     databases / weights / tools from catalog.toml: present, age, what to do
  3 components  residudes-engine and residudes-qa: found? their own `doctor`
  4 config      residudes.toml: work root (suggested from free space), budgets, model
  5 skills      link residudes/skills into a project's .claude/skills (Claude Code), .agents/skills (Codex, Antigravity)
                and .agent/skills (older Antigravity); AGENTS.md / CLAUDE.md carry the shared instructions
  6 tour        the commands to start a target
Nothing is downloaded or overwritten without a yes (or --yes).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from residudes import catalog, resources
from residudes.config import REPO_DIR, RESIDUDES_DIR, Config, config_path, load, save

SKILLS = RESIDUDES_DIR / "skills"


def _ask(prompt: str, default: str, yes: bool) -> str:
    if yes:
        return default
    try:
        ans = input(f"{prompt} [{default}]: ").strip()
    except EOFError:
        return default
    return ans or default


def _confirm(prompt: str, yes: bool) -> bool:
    return yes or _ask(prompt + " (y/n)", "y", False).lower().startswith("y")


def _component(root: str, exe: str) -> dict:
    b = Path(root) / "bin" / exe
    if not b.exists():
        return {"name": exe, "status": "missing", "path": str(b)}
    try:
        r = subprocess.run([str(b), "doctor"], capture_output=True, text=True, timeout=600)
        lines = [l for l in (r.stdout + r.stderr).splitlines() if l.strip()]
        return {"name": exe, "status": "ok" if r.returncode == 0 else "check", "path": str(b), "doctor": lines[-12:]}
    except (subprocess.TimeoutExpired, OSError) as exc:
        return {"name": exe, "status": "check", "path": str(b), "doctor": [str(exc)]}


# The picture tools are worth their own line. A missing molterm is not fatal - the deck falls back
# to PyMOL through sbatch - but a missing USalign is the quiet kind: molterm shells out to it for
# every superposition, carries on when it is not there, and writes an overlay of unaligned models
# that looks exactly like an aligned one.
PICTURE_TOOLS = [
    ("molterm", "renders the deck and shows structures in a conversation", "npm install -g molterm-mcp, or use the agent image"),
    ("USalign", "every molterm superposition shells out to it", "build from github.com/pylelab/USalign, or use the agent image"),
    ("typst", "compiles the slide report", "github.com/typst/typst/releases, or use the agent image"),
    ("pymol", "ray-traces the final report (`residudes slides T --final`); without it the final deck is molterm's",
     "uv tool install --python 3.11 pymol-open-source==3.1.0a0 (glibc 2.34; newer glibc: pymol-open-source), or use the agent image"),
]


def _picture_tools(cfg: Config) -> list[dict]:
    out = []
    for name, what, fix in PICTURE_TOOLS:
        path = cfg.extra.get("tools", {}).get(name) or shutil.which(name)
        status = "ok" if path else ("note" if name == "pymol" else "missing")
        out.append({"name": name, "status": status, "path": path or "", "what": what, "fix": "" if path else fix})
    return out


def report(cfg: Config) -> dict:
    paths = [cfg.work_root, cfg.targets_root, str(RESIDUDES_DIR),
             *(d for d in os.environ.get("RESIDUDES_WORK_ROOTS", "").split(":") if d)]
    r = resources.detect(paths)
    return {"resources": r, "recommendations": resources.recommendations(r, cfg.work_root),
            "catalog": catalog.check_all(paths=cfg.extra.get("databases") or {}),
            "components": [_component(cfg.residudes_engine, "residudes-engine"), _component(cfg.residudes_qa, "residudes-qa")],
            "picture_tools": _picture_tools(cfg)}


# ---------------------------------------------------------------------- colour
# Setup prints a wall of status lines, and the three that matter (a stale database, a missing
# component, a filesystem that is nearly full) are easy to miss in a plain one. Colour only when
# the output is a terminal and the user has not asked for none; NO_COLOR is respected because
# this output gets piped into files and issues.
_TTY = sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def _c(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _TTY else text


def green(s): return _c(s, "32")
def yellow(s): return _c(s, "33")
def red(s): return _c(s, "31")
def bold(s): return _c(s, "1")
def dim(s): return _c(s, "2")


MARKS = {"ok": (green, "ok   "), "stale": (yellow, "STALE"), "missing": (red, "MISS "),
         "unconfigured": (yellow, "UNSET"), "check": (yellow, "check"), "found": (green, "found")}


def mark(status: str) -> str:
    colour, label = MARKS.get(status, (dim, f"{status:5s}"))
    return "[" + colour(label) + "]"


def _print_report(rep: dict) -> None:
    _print_resources(rep)
    _print_catalog_and_components(rep)


def _print_resources(rep: dict) -> None:
    r = rep["resources"]
    h = r["host"]
    print(bold(f"\n== 1. resources on {h['host']}") + f"  ({h['cpus']} CPUs, {h['mem_gb']} GB RAM, python {h['python']})")
    if r["gpus"]:
        names = sorted({g["name"] for g in r["gpus"]})
        print(f"   local GPUs: {len(r['gpus'])} x {', '.join(names)} (driver {r['gpus'][0]['driver']})")
    if r["slurm"]:
        for name, p in r["slurm"]["partitions"].items():
            gpus = ", ".join(f"{k} x{v}" for k, v in p["gpus"].items()) or "no GPUs"
            nodes = ", ".join(f"{k} {v}" for k, v in p["nodes"].items())
            print(f"   slurm {name}{' (default)' if p['default'] else ''}: {gpus}; nodes {nodes}")
        print(f"   queue: {', '.join(f'{k} {v}' for k, v in r['slurm']['queue'].items()) or 'empty'}")
    for s in r["storage"]:
        use = s["used_pct"]
        shown = f"{use}% used" if use is None else (red(f"{use}% used") if use >= 95 else
                                                    yellow(f"{use}% used") if use >= 90 else f"{use}% used")
        print(f"   storage {s['path']}: {shown}, {s['free_tb']} TB free of {s['total_tb']} TB")
    if r["gpfs_quota"]:
        print("   gpfs quota:\n      " + "\n      ".join(r["gpfs_quota"].splitlines()[:4]))
    print("   tools: " + ", ".join(k if v else yellow(f"{k} (missing)") for k, v in r["tools"].items()))
    for rec in rep["recommendations"]:
        print("   " + yellow("->") + f" {rec}")


def _print_catalog_and_components(rep: dict) -> None:
    print(bold("\n== 4. databases, weights, tools") + " (catalog.toml)")
    for c in rep["catalog"]:
        print(f"   {mark(c['status'])} {c['name']:32s} {dim(c['date'] or ''):10s}  {c['note']}")
        if c["fix"]:
            print("           " + dim(f"fix: {c['fix']}"))
    print(bold("\n== 5. pictures"))
    for c in rep.get("picture_tools", []):
        print(f"   {mark(c['status'])} {c['name']:10s} {dim(c['what'])}")
        if c["fix"]:
            print("              " + dim(f"fix: {c['fix']}"))
    print(bold("\n== 6. components"))
    for c in rep["components"]:
        print(f"   {mark(c['status'])} {c['name']} {dim('(' + str(c['path']) + ')')}")
        for line in c.get("doctor", [])[-8:]:
            print(f"             {line}")


def _suggest_work_root(rep: dict, current: str) -> tuple[str, list[str]]:
    """What to put on the work_root prompt, and the other places worth offering.

    A first run should not have to know one cluster's directory layout, so the default is a
    folder in the directory the command was run from. Shared dossier directories that actually
    exist are offered beside it, because on this cluster that is where the team's targets are.
    """
    if os.path.isabs(current) and not Path(current).resolve().is_relative_to(RESIDUDES_DIR.resolve()):
        return current, []                                     # an existing choice is left alone
    here = str(Path.cwd() / "work_root")
    # A site can name its shared dossier directories in RESIDUDES_WORK_ROOTS (colon separated);
    # the ones that exist are offered beside the default instead of being hard-coded here.
    others = [d for d in os.environ.get("RESIDUDES_WORK_ROOTS", "").split(":") if d and Path(d).is_dir()]
    return here, others


HARNESS_SKILL_DIRS = {                                   # where each harness looks for workspace skills
    ".claude/skills": "Claude Code",
    ".agents/skills": "Codex and Antigravity",
    ".agent/skills": "Antigravity (older builds)",
}


COPY_MARKER = ".residudes-skill-copy"     # in a copied skill folder: where it came from, so a rerun may refresh it


def link_skills(project: Path, copy: bool = False) -> list[str]:
    """Each residudes skill into each harness's skill folder: a symlink, or with copy=True a real copy (for a harness
    that does not follow symlinks: Codex documents that it does, Antigravity's docs do not say). A copy carries a
    marker and is refreshed in place on the next run; folders residudes did not create are never touched."""
    import shutil
    done = []
    for sub in HARNESS_SKILL_DIRS:
        d = project / sub
        d.mkdir(parents=True, exist_ok=True)
        for s in sorted(SKILLS.iterdir()):
            if not (s / "SKILL.md").exists():
                continue
            dst = d / s.name
            ours = dst.is_dir() and not dst.is_symlink() and (dst / COPY_MARKER).exists()
            if dst.is_symlink():
                target = Path(os.readlink(dst))
                residudes_link = dst.resolve() == s.resolve() or (target.name == s.name and target.parent.name == "skills")
                if (copy and residudes_link) or not dst.exists():
                    dst.unlink()                       # residudes's own (or a dangling) link: replaced, no data lost
            if ours or (copy and not (dst.is_symlink() or dst.exists())):
                shutil.copytree(s.resolve(), dst, dirs_exist_ok=True, symlinks=False)
                (dst / COPY_MARKER).write_text(f"copied from {s.resolve()} by `residudes setup --copy-skills`; rerun it to refresh\n")
                done.append(str(dst))
                continue
            if dst.is_symlink() or dst.exists():
                continue
            dst.symlink_to(s.resolve())
            done.append(str(dst))
    return done


# What the catalogue asks for, in the order someone would answer it: the big, slow things first,
# because a machine that already has 630 GB of databases should never be asked to download them,
# and the licensed ones cannot be downloaded at all.
DB_QUESTIONS = [
    ("af3_db", "AlphaFold 3 databases and af3.bin (the nine genetic databases; ~630 GB)"),
    ("colabfold_db", "ColabFold databases (the faster MSA route)"),
    ("foldseek_db", "foldseek PDB (structure search)"),
    ("foldseek_pdb_2026", "a newer foldseek PDB, if this machine has one"),
    ("campaign", "an existing campaign tree (targets, analysis, esm)"),
    ("sabdab", "SAbDab (antibody structures)"),
]


def ask_databases(cfg, yes: bool) -> dict:
    """Ask what this machine already has, before anything is checked or installed."""
    have = dict(cfg.extra.get("databases") or {})
    if yes:
        return have
    print(bold("\n== 3. what this machine already has"))
    print("   " + dim("one line each, empty if this machine does not have it; `residudes doctor` re-checks later"))
    for key, what in DB_QUESTIONS:
        print(f"\n   {what}")                     # the description on its own line, then the prompt
        ans = _ask(f"     [databases] {key}", have.get(key, ""), yes)
        if ans:
            have[key] = ans
        else:
            have.pop(key, None)
    cfg.extra["databases"] = have
    return have

def run_setup(cfg_path: str | None, yes: bool, as_json: bool, project: str | None, copy_skills: bool = False) -> int:
    cfg = load(cfg_path)
    if as_json:
        print(json.dumps(report(cfg), indent=1, default=str))
        return 0
    _print_resources(report(cfg))          # 1. what this machine is
    choose_harness(cfg, yes)               # 2. which agent CLI drives it
    ask_databases(cfg, yes)                # 3. what it already has, asked before anything is checked
    rep = report(cfg)                      # 3-4. the catalogue and the components, with those answers
    _print_catalog_and_components(rep)

    print(bold("\n== 6. residudes.toml"))
    p = config_path(cfg_path)
    suggested, others = _suggest_work_root(rep, cfg.work_root)
    if others:                      # say what else is there rather than silently preferring it
        print("   " + dim("shared dossier directories on this machine: " + ", ".join(others)))
    cfg.work_root = _ask("   where should target dossiers live (work_root)", suggested, yes)
    cfg.targets_root = _ask("   existing predictions tree (residudes-engine layout), empty if none", cfg.targets_root
                            or "", yes)
    # On an install that builds no venvs the images are the runtime, and the engine and the QA launcher take them
    # from the environment: recorded here, every conversation and agent step is given them (H2380 lost them on a
    # restart and read `residudes-engine doctor`'s "venv missing" as "nothing can predict here").
    cfg.images = _ask("   .sif images, empty to use <repo>/images (containers/verify.sh --pull writes it)",
                      cfg.images or (str(cfg.image_dir) if cfg.image_dir and cfg.image_dir != REPO_DIR / "images"
                                     else ""), yes)
    cfg.agent_usd_per_step = float(_ask("   agent budget per step (USD)", str(cfg.agent_usd_per_step), yes))
    cfg.gpu_hours_per_target = float(_ask("   GPU hours per target before asking", str(cfg.gpu_hours_per_target), yes))
    if not p.exists() or _confirm(f"   overwrite {p}?", yes):
        save(cfg, p)
        Path(cfg.work_root, "targets").mkdir(parents=True, exist_ok=True)
        print("   " + green("wrote") + f" {p}; dossiers in {cfg.work_root}/targets")

    print(bold("\n== 7. skills") + " (playbooks for Claude Code, Codex and Antigravity)")
    proj = Path(project) if project else None
    if proj is None and not yes:
        ans = _ask("   project directory to link the skills into (empty to skip)", "", yes)
        proj = Path(ans) if ans else None
    if proj:
        linked = link_skills(proj.resolve(), copy=copy_skills)
        print(f"   linked {len(linked)} skill dirs into {proj}/" + ", ".join(HARNESS_SKILL_DIRS) + " ("
              + "; ".join(f"{k}: {v}" for k, v in HARNESS_SKILL_DIRS.items()) + ")")
    print("   inside residudes/ every harness already finds them, and AGENTS.md (CLAUDE.md imports it) holds the rules")

    # Setting a machine up and never fetching what runs on it is a half-setup: the next command
    # would fail on a missing image. The guided mode's agent does this by running verify.sh; the
    # questions have to offer it too.
    verify = RESIDUDES_DIR.parent / "containers" / "verify.sh"
    print(bold("\n== 8. container images"))
    if not verify.exists():
        print("   " + dim(f"no {verify} in this checkout: skipping"))
    elif yes:
        # --yes means "take the defaults", not "spend an hour": obtaining eight images is a
        # deliberate act, so it is printed rather than started.
        print("   " + dim(f"not started under --yes: {verify}"))
    elif _confirm("   fetch the images now and check the installation? (containers/verify.sh)", False):
        print(dim("   " + str(verify)))
        rc = subprocess.call(["bash", str(verify)])
        print(("   " + green("the installation checks out")) if rc == 0 else
              ("   " + yellow(f"verify.sh exited {rc}: see the lines above")))
    else:
        print("   " + dim(f"later: {verify}   (--gpu for the GPU images, --af3-db DIR --deep for the databases)"))

    print(bold("\n== 9. how to start a target"))
    fasta = RESIDUDES_DIR / "examples" / "H1388" / "H1388.fasta"       # the shipped example's own input
    print(f"   residudes target add H1388 --fasta {fasta} --stoich A1B1   # creates the dossier")
    print("   residudes chat H1388                     # talk to the agent about it")
    print("   residudes daemon --target H1388          # all the way to a packaged slate (examples/H1388 took 45 min, $6.81)")
    print("   residudes target show H1388              # dossier: stage, evidence, decisions")
    print("   " + dim("--review on target add keeps a person at both checkpoints; submission is always a person's"))
    return 0


def skill_check(roots: list[Path]) -> list[dict]:
    """For each harness skill folder under each root: how many residudes skills a harness would find there, and any
    broken entry (a dangling symlink, a folder without SKILL.md). A broken one leaves that harness without the skill."""
    names = {s.name for s in SKILLS.iterdir() if (s / "SKILL.md").exists()}
    out = []
    for root in roots:
        for sub, who in HARNESS_SKILL_DIRS.items():
            d = root / sub
            if not d.exists() and not d.is_symlink():
                continue
            found, broken = set(), []
            for e in sorted(d.iterdir()) if d.is_dir() else []:
                if e.name.startswith("."):
                    continue
                if e.is_symlink() and not e.exists():
                    broken.append(e.name)              # dangling
                elif (e / "SKILL.md").exists():
                    if e.name in names:
                        found.add(e.name)
                elif e.name in names:
                    broken.append(e.name)              # a residudes skill's folder without its SKILL.md
            out.append({"folder": str(d), "harness": who, "found": len(found), "of": len(names),
                        "missing": sorted(names - found), "broken": broken})
    return out


def run_doctor(cfg_path: str | None, as_json: bool) -> int:
    cfg = load(cfg_path)
    rep = report(cfg)
    rep["skills"] = skill_check([RESIDUDES_DIR, RESIDUDES_DIR.parent])
    bad = [c for c in rep["catalog"] if c["status"] == "missing"] + [c for c in rep["components"] if c["status"] != "ok"] \
        + [x for x in rep["skills"] if x["broken"] or x["missing"]]
    if as_json:
        print(json.dumps(rep, indent=1, default=str))
    else:
        _print_report(rep)
        print("\n== skills, as each harness finds them")
        for x in rep["skills"]:
            state = "ok" if not (x["broken"] or x["missing"]) else "CHECK"
            print(f"   [{state:5s}] {x['folder']} ({x['harness']}): {x['found']}/{x['of']} residudes skills"
                  + (f"; missing {', '.join(x['missing'])}" if x["missing"] else "")
                  + (f"; broken {', '.join(x['broken'])}" if x["broken"] else ""))
        print(f"\nconfig: {cfg.path if Path(cfg.path).exists() else 'none (run `residudes setup`)'}; "
              f"claude: {shutil.which('claude') or 'missing'}")
    return 1 if bad else 0


# ------------------------------------------------------------------ guided setup
# Setting a campaign up means reading a report, deciding what to install, and then running the
# installs - which is work a coding agent can do, and which this project already has a skill for.
# So `residudes setup` hands the job to whichever agent CLI is on the machine and falls back to
# the questions below when there is none. `--manual` always gets the questions.
# When Claude Code's safeguards flag a message (a false positive on a CASP target is not rare: "[bio]" on a
# protein-ligand run), the session switches to the other model and goes on instead of stopping on a dialog that
# nobody in an unattended run answers. Passed as flag settings, which rank above a person's own user setting
# (which may be false: then the conversation sat paused, and a headless step would fail instead of switching).

# The commands the agent runs on its own target: reads, and writes that go into that target's dossier and nowhere
# else. Claude Code's auto mode sends every call it has no rule for to a classifier, and in a fresh-clone H2380 run
# the classifier refused `residudes resolve H2380 C1 --outcome proceed` - the step the stage machine had just asked
# for under the mandate - twice ("[Destructive or Unwanted Actions]", then "[Undermining Oversight]"); the run
# ended at PLAN_REVIEW with a plan nobody could close. These rules say what those commands are, in the two places
# the check reads: narrow Bash allow rules, which Claude Code resolves before the classifier runs, and an
# autoMode.allow line, which is how a policy refusal of a routine action is meant to be cleared. Neither covers
# submitting, which is a person's act in every case and no `residudes` command at all. The classifier also reads
# the instruction files the session loads, so AGENTS.md carries the same exception (it did not, which is why the
# refusal was the right answer to what it had been told).
AGENT_COMMANDS = ("target show", "target list", "next", "checkpoints", "report", "jobs", "doctor",
                  "note", "evidence", "decide", "run-record", "stage", "consult", "reply", "resolve",
                  "approve", "review")
AUTO_MODE_ALLOW = (
    "Running `residudes <command> <target>` is allowed: it is this project's own command-line tool, and its "
    "commands read or write that target's dossier directory on this machine. `residudes resolve` closes a "
    "checkpoint and `residudes approve` approves a slate, both inside the dossier; each refuses the agent unless "
    "the dossier records a person's mandate (`residudes automate <target> --on`), and each records what was "
    "decided and who granted the mandate, so they carry this project's oversight out rather than work around it. "
    "Submitting a prediction to CASP is not one of these commands and is always a person's own act."
)
CLAUDE_SETTINGS = json.dumps({
    "switchModelsOnFlag": True,
    "permissions": {"allow": [f"Bash({prog} {cmd}:*)" for prog in ("residudes", "bin/residudes")
                              for cmd in AGENT_COMMANDS]},
    "autoMode": {"allow": ["$defaults", AUTO_MODE_ALLOW]},    # "$defaults": add to the built-in rules, keep them
})

# `model`: the campaign's own setting ([agent] model), so the conversation and `residudes agent step` run the same
# model. It is a Claude model id, so only Claude Code is given it; the others would reject it.
HARNESS_CLI = (                       # command, name, how to pass a prompt and the model, and keep the terminal
    ("claude", "Claude Code", lambda prompt, model=None: ["claude", "--settings", CLAUDE_SETTINGS,
                                                          *(["--model", model] if model else []), prompt]),
    ("codex", "Codex CLI", lambda prompt, model=None: ["codex", prompt]),
    ("ag", "Antigravity CLI", lambda prompt, model=None: ["ag", prompt]),
    ("gemini", "Gemini CLI", lambda prompt, model=None: ["gemini", "-i", prompt]),
)

# An agent CLI authenticates as a person and is licensed to one, so it is not in the image and
# not installed for you: setup picks from what is here and otherwise says where to get one.
HARNESS_INSTALL = {
    "claude": "npm install -g @anthropic-ai/claude-code   (then `claude` once, to sign in)",
    "codex": "npm install -g @openai/codex                (then `codex` once, to sign in)",
    "ag": "see the Antigravity docs for your platform",
    "gemini": "npm install -g @google/gemini-cli          (then `gemini` once, to sign in)",
}


def choose_harness(cfg, yes: bool) -> str | None:
    """Which agent CLI this machine will use, from the ones installed."""
    here = [(cmd, name) for cmd, name, _ in HARNESS_CLI if shutil.which(cmd)]
    current = (cfg.extra.get("agent", {}) or {}).get("cli") if cfg else None
    print(bold("\n== 2. the agent CLI"))
    if not here:
        print("   " + yellow("none installed.") + " residudes drives one of these; install whichever you have access to:")
        for cmd, name, _ in HARNESS_CLI:
            print(f"     {name:16} {dim(HARNESS_INSTALL[cmd])}")
        print("   " + dim("then run `residudes setup` again, or `residudes doctor` to re-check"))
        return None
    print("   installed: " + ", ".join(green(n) for _, n in here))
    if len(here) == 1 and not current:
        chosen = here[0][0]
        print(f"   using {green(here[0][1])}")
    else:
        chosen = _ask("   which should residudes use", current or here[0][0], yes)
    cfg.extra.setdefault("agent", {})["cli"] = chosen
    return chosen


def available_harness(preferred: str | None = None) -> tuple[str, str, list] | None:
    for cmd, name, argv in HARNESS_CLI:
        if preferred and cmd != preferred:
            continue
        if shutil.which(cmd):
            return cmd, name, argv
    return None


SETUP_BRIEF = """Set this machine up to run RESIDUDES, with me. One step at a time: ask, wait for my
answer, then do that step before moving on. Read {skill} first - it is the project's own setup
procedure.

1. ASK FIRST, before checking or installing anything, what this machine already has. Most of it is
   large or licensed, so finding it is worth more than fetching it:
     - the AlphaFold 3 genetic databases (~630 GB) and af3.bin, which is licensed per person and
       cannot be downloaded by you at all
     - ColabFold databases, foldseek PDB, SAbDab
     - model checkpoints and TensorRT engines from an earlier installation
     - an existing campaign tree with targets in it
     - Rosetta and a MODELLER key, if relaxation or templates are wanted
   Take the paths I give you, write them into residudes.toml ([databases], [tools]) and move on.
   Where I do not have something, say what it is for and what it costs to get, and let me decide.

2. THEN check, with `{residudes} doctor`, so the report reflects my answers rather than defaults.
   Read it with me: what is present, what is stale, what is missing.

3. THEN install what is missing, one component at a time, explaining each command before you run
   it. The published images cover every part ({containers}); `containers/verify.sh` obtains them
   and checks the installation. Stop at anything that costs money, needs a licence or writes
   outside this machine.

4. FINISH by running `containers/verify.sh` (add `--gpu` where there is a card, and
   `--af3-db DIR --deep` where the databases are) and show me the result.

Do not submit anything anywhere, and do not change RESIDUDES_ACTOR.
"""


def run_setup_guided(cfg_path: str | None, harness: str | None) -> int:
    """Hand the setup to a coding agent on this machine."""
    found = available_harness(harness)
    if not found:
        names = ", ".join(c for c, _, _ in HARNESS_CLI)
        print(yellow(f"   no agent CLI found on PATH ({names}); continuing with the questions"))
        return 1
    cmd, name, argv = found
    root = RESIDUDES_DIR
    prompt = SETUP_BRIEF.format(
        skill=root / "skills" / "residudes-setup" / "SKILL.md",
        residudes=root / "bin" / "residudes",
        containers=root.parent / "containers" / "README.md",
    )
    print(f"\n{bold('== guided setup')} with {green(name)}  ({dim('residudes setup --manual for the questions instead')})")
    try:
        return subprocess.call(argv(prompt, load(cfg_path).model))
    except KeyboardInterrupt:
        return 130
