# RESIDUDES: instructions for coding agents

This repository holds three tools from the DeepFold team's CASP17 entry:

| folder | what it is | its own instructions |
|---|---|---|
| `residudes/` | the campaign agent: target analysis, checkpoints with a person, slate | `residudes/AGENTS.md` (read it before any campaign work) |
| `residudes-engine/` | inputs and predictions: Protenix v2, OpenFold 3, Boltz-2, AlphaFold 3, ESMFold2 on PyTorch, TensorRT or JAX | `residudes-engine/README.md` |
| `residudes-qa/` | QA of a prediction pool: interface scores, clustering, plots | `residudes-qa/README.md` |

Harnesses read this file (Codex, Antigravity) or `CLAUDE.md` (Claude Code, which imports it). Opened from here,
they find residudes's skills through `.agents/skills`, `.agent/skills` and `.claude/skills`, which link to
`residudes/skills`. For work on a target, run from `residudes/` (`cd residudes`), where `residudes/AGENTS.md` applies.

Rules that hold everywhere in this repository:
- **Heavy compute** (predictions, QA, scoring) goes through `sbatch` or the pueue queues, never on a login node.
- **Never:**
  - delete recursively, or scan shared storage (`/`, `/gpfs`, `/store`);
  - poll faster than once a minute;
  - force-push.
- **Never act outward.** Do not submit to CASP, and do not change `RESIDUDES_ACTOR`. Submitting is a person's act in
  every case.
- **A target's own decisions are not outward.** `residudes approve` and `residudes resolve` write a decision into
  that target's dossier on this machine. They are yours to run when the dossier records a person's mandate
  (`residudes automate T --on`, which `residudes target add` gives by default and `residudes chat T --auto` grants
  with the conversation); without one the command refuses you and a person answers. What you decide under a mandate
  is recorded with who granted it. `residudes/AGENTS.md` has the whole of it.
- **Unreleased natives.** Results scored against an unreleased native structure do not go into git.
