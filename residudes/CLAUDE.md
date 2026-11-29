@AGENTS.md

## Claude Code

- `.claude/skills` links to `skills/`.
- `.claude/settings.json` treats this session as the agent:
  - `RESIDUDES_ACTOR=agent`, so `residudes approve` and `residudes resolve` refuse unless that target's dossier
    records a person's mandate;
  - the commands that read a dossier or write a decision into one are allowed, so auto mode's classifier does not
    judge them one at a time (asked to, it refused a mandated `residudes resolve` on H2380);
  - nothing is denied: whether a step is the agent's depends on the target's mandate, which only the CLI knows.
- A project's allow list applies only in a trusted workspace, and `autoMode` is never read from one, so `residudes
  chat` passes both to the CLI itself with `--settings` (`setup.CLAUDE_SETTINGS`). In a headless run, pass the
  tools with `--allowedTools`.
