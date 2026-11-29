"""The conversation sessions: what `residudes` and `residudes chat` promise."""
from residudes import chat


def test_the_brief_names_the_target_and_the_dossier():
    """A session cannot start without it, and nothing else in the tests starts one."""
    text = chat.BRIEF.format(target="T1234", ddir="/w/targets/T1234")
    assert "T1234" in text and "/w/targets/T1234" in text
    assert "never submit" in text and "unless the" in text   # the rules hold inside a conversation too
    assert "[auto]" in text and "nobody answers in between" in text   # and what auto's lines ask of it


def test_one_session_holds_a_window_per_target():
    """`residudes chat T` and `tmux select-window -t residudes:T` have to mean the same window."""
    assert chat.SESSION == "residudes"                  # one session, so `tmux ls` stays one line
    assert chat.LEAVE == "ctrl-b d"                     # tmux's own keys, not ones we invented
    assert chat.SWITCH == "ctrl-b w"


def test_ago_reads_a_session_timestamp():
    assert chat._ago("not a date") == ""
    assert chat._ago("2020-01-01 00:00").endswith("d")


def test_auto_types_only_into_a_quiet_conversation():
    """Auto asks for the next step, never over the agent, a dialog or a person's typing, and never waits on a person."""
    from residudes import auto
    from residudes.dossier import Dossier
    d = Dossier(target="T1234", stage="NEW")
    quiet = {"busy": False, "dialog": False, "typed": "", "quiet": 120.0}
    what, text = auto.decide(d, quiet)
    assert what == "ask" and text.startswith("[auto] Next step for T1234 (NEW)") and "\n" not in text
    for change, why in ((dict(busy=True), "working"), (dict(dialog=True), "dialog"), (dict(typed="hm"), "typing"),
                        (dict(quiet=5.0), "recent"), (dict(ready=False), "starting")):
        assert why in auto.decide(d, {**quiet, **change})[1]
    assert auto.decide(Dossier(target="T1234", stage="PACKAGED"), quiet) == ("done", "PACKAGED")
    d.note("agent", "NEEDS HUMAN: two stoichiometries the pool cannot separate")
    what, text = auto.decide(d, quiet)                       # auto has no pause: the agent is told to decide it
    assert what == "ask" and "will not be answered" in text and "do not write NEEDS HUMAN" in text


def test_auto_ends_stuck_when_the_agent_cli_pauses_the_session():
    """The paused screen keeps redrawing: read as recent activity, auto waited on it for good."""
    from residudes import auto
    from residudes.dossier import Dossier
    screen = """  Session paused
  Opus 5.5's safeguards flagged this session. You may be seeing this for the
  first time ...
  Details: `[bio]`
  ❯ 1. Switch to Opus 5
    2. Edit prompt and retry with Opus 5.5"""
    assert auto.halted(screen) == "its safeguards paused the session [bio]"
    assert auto.halted("❯ draft text\n esc to interrupt") == ""
    p = {"busy": False, "dialog": False, "typed": "", "quiet": 0.5, "ready": True, "halted": auto.halted(screen)}
    what, why = auto.decide(Dossier(target="T1234", stage="NEW"), p)
    assert what == "done" and why.startswith("stuck at NEW: the agent CLI paused") and "a person decides" in why



def test_auto_goes_on_when_the_agent_cli_switched_models_itself():
    """chat starts Claude Code with switchModelsOnFlag: a flagged message is answered by the other model and the
    conversation goes on. That notice must not end auto as stuck (H2380 at NEW, the agent still working)."""
    from residudes import auto
    from residudes.dossier import Dossier
    screen = """  Opus 5.5's safeguards flagged this session. You may be seeing this for the first time: Opus 5.5 is more
  capable and has stronger safeguards as a result, which can sometimes flag biology-research-adjacent work. We're
  improving these safeguards to reduce the amount of incorrectly flagged messages. Opus 5 is
  answering instead, or you can edit and retry with Opus 5.5. Send feedback with /feedback or learn more
  Details: `[bio]`
  ⎿  Tip: change model switching in /config
● Picking up where that stopped
✶ Misting… (2m 45s · ↓ 8.2k tokens)
❯
  ⚠ switched to Opus 5 after a flagged message · /model
  ⏵⏵ auto mode on (shift+tab to cycle) · esc to interrupt"""
    assert auto.halted(screen) == ""
    p = {"busy": True, "dialog": False, "typed": "", "quiet": 0.5, "ready": True, "halted": auto.halted(screen)}
    assert auto.decide(Dossier(target="T1234", stage="NEW"), p) == ("wait", "the agent is working")
    # the pause screen itself, wrapped mid-phrase, still ends auto for a person
    assert auto.halted("  Session paused\n  Opus 5.5's safeguards\n  flagged this session.\n  Details: `[bio]`") \
        == "its safeguards paused the session [bio]"

def test_auto_goes_on_when_one_ask_was_refused_by_the_model_s_safeguards():
    """The third "safeguards flagged" screen: an API error on one message, with the fallback model already in use
    and nothing left to switch to. The conversation is open and the next ask can be answered - H2380 was ended at
    PLAN_REVIEW on it, its checkpoint just closed and its inputs built."""
    from residudes import auto
    from residudes.dossier import Dossier
    screen = """● API Error: Opus 5's safeguards flagged this message
  (https://www.anthropic.com/legal/aup). Our intentionally broad safeguards allow us to deliver more capabilities
  faster, but can sometimes flag legitimate biology tasks. Claude Code can't respond to
  this message with Opus 5.
  Double press esc to edit your last message, or try a different model with /model.
  Details: `[bio]`
❯
  ⚠ switched to Opus 5 after a flagged message · /model
  ⏵⏵ auto mode on (shift+tab to cycle)"""
    assert auto.halted(screen) == ""                                     # not the dialog: nobody has to answer it
    assert auto.flagged(screen).startswith("the model's safeguards refused an ask [bio]")
    assert "change model with /model" in auto.flagged(screen)            # what a person can do, if they are there
    p = {"busy": False, "dialog": False, "typed": "", "quiet": 120.0, "ready": True, "halted": auto.halted(screen),
         "flagged": auto.flagged(screen)}
    what, text = auto.decide(Dossier(target="H2380", stage="PLAN_REVIEW"), p)
    assert what == "ask" and text.startswith("[auto] Next step for H2380 (PLAN_REVIEW)")
    paused = "  Session paused\n  Opus 5.5's safeguards flagged this session.\n  Details: `[bio]`"
    assert auto.flagged(paused) == "" and auto.halted(paused)            # the dialog is still a person's
    assert auto.flagged("● Picking up where that stopped\n❯") == ""


def test_auto_counts_every_way_the_agent_records_something():
    """The no-progress guard read the dossier log, which `evidence`, `decide`, `slate --models` and `run-record` do
    not write to: H2380 proposed two slates and recorded a decision at RESULTS_REVIEW and auto saw nothing new."""
    from residudes import auto
    from residudes.dossier import Dossier
    d = Dossier(target="H2380", stage="RESULTS_REVIEW")
    was = auto.recorded(d)
    d.note("residudes", "auto on")                                   # auto's own notes are not the agent's work
    assert auto.recorded(d) == was
    d.evidence.setdefault("slate_proposal", []).append({"value": {"version": 1}})
    assert auto.recorded(d) != was
    was = auto.recorded(d)
    d.decide("agent", "selection", "these five", evidence=["pool"])
    assert auto.recorded(d) != was
    was = auto.recorded(d)
    d.runs.append({"job": "357283", "what": "pt2 v4 seed 1"})
    assert auto.recorded(d) != was


def test_auto_tells_typing_from_a_suggestion():
    """Claude Code draws its suggested prompt grey after the ❯; what a person types is in the normal colour."""
    from residudes import auto
    assert auto.typed("\x1b[38;5;246m❯\u00a0\x1b[39m\n") == ""                                  # empty
    assert auto.typed("\x1b[39m❯\u00a0draft text\n") == "draft text"                               # typed
    assert auto.typed("\x1b[39m❯\u00a0\x1b[2mshow the slate superposed\x1b[22m\n") == ""        # suggested
    assert auto.typed("\x1b[39m❯\u00a0\x1b[38;5;246mshow the slate\x1b[39m\n") == ""
    assert auto.typed("no prompt here") == ""
    chip = "\x1b[39m❯\u00a0\x1b[38;5;74m[⧉ In auto.py] \x1b[2m\x1b[39m[auto] Advance T1364\x1b[0m\n"
    assert auto.typed(chip) == ""                          # an editor's file chip plus a suggestion: nobody typing


def test_auto_is_the_default_and_by_hand_is_remembered(tmp_path, monkeypatch):
    """--no-auto is remembered; the list says who moves a target on; the daemon defers; only a person turns it on."""
    import json
    import os
    from residudes import auto, daemon
    from residudes.config import Config
    from residudes.dossier import Dossier
    cfg = Config(work_root=str(tmp_path))
    Dossier(target="T1234").save(cfg.targets_dir)
    monkeypatch.setattr(chat, "_tmux", lambda *a, **k: __import__("subprocess").CompletedProcess(a, 1, "", ""))
    assert not auto.by_hand(cfg, "T1234") and auto.status(cfg, "T1234") == ""
    print(auto.stop(cfg, "T1234", remember=True))
    assert auto.by_hand(cfg, "T1234")                              # --no-auto is remembered
    rec = cfg.targets_dir / "T1234" / auto.STATE
    rec.write_text(json.dumps({"pid": os.getpid(), "since": "now"}))
    monkeypatch.setattr(auto, "running", lambda c, t: {"pid": 1} if t == "T1234" else None)
    assert auto.status(cfg, "T1234") == "auto"
    d = Dossier.load(cfg.targets_dir, "T1234")
    assert "conversation (auto)" in daemon._round_target(cfg, d, None, 3, {})   # one agent per target
    assert "only a person" in auto.start(cfg, "T1234", "agent")                  # it hands over the checkpoints
    assert "▶ auto" in chat._moves({"moves": "auto", "waiting": ""})
    assert "✓ auto done" in chat._moves({"moves": "done", "waiting": "you (submit)"})
    assert "✗ auto stuck" in chat._moves({"moves": "stuck", "waiting": ""})
    assert "paused" in chat._moves({"moves": "daemon", "waiting": "you (C1)"})      # only the daemon pauses
    assert "manual" in chat._moves({"moves": "", "waiting": ""})


def test_help_shows_a_person_the_short_list(capsys):
    """`-h` is for a person: the agent's recording commands stay out of it but keep working."""
    from residudes import cli
    try:
        cli._main(["-h"])
    except SystemExit:
        pass
    out = capsys.readouterr().out
    assert "residudes chat T1234" in out and "waiting for you" in out
    for hidden in ("evidence", "run-record", "gate"):
        assert f"    {hidden} " not in out            # not listed
    assert "residudes help --all" in out              # but findable


def test_a_session_brings_the_structure_tools(tmp_path):
    """A conversation about a shape needs to be able to show it."""
    import json
    path = chat.write_mcp_config(tmp_path)
    assert path and path.name == ".mcp.json"
    cfg = json.loads(path.read_text())
    assert "molterm" in cfg["mcpServers"]
    assert chat.write_mcp_config(tmp_path) is None          # someone else's file is left alone


def test_the_daemon_goes_on_at_once_after_a_step_that_moved_a_target():
    from residudes import daemon
    moved = ["T1431: step success $0.41 IDENTIFIED -> HYPOTHESES", "H1388: waiting on jobs"]
    assert daemon.next_wait(moved, 300) == 60
    assert daemon.next_wait(["T1431: step success $0.3 RUNNING -> RUNNING", "H1388: NEEDS HUMAN"], 300) == 300
    assert daemon.next_wait(["H1388: waiting on jobs"], 300) == 300


def test_agent_sessions_switch_models_when_a_message_is_flagged():
    """A flagged message paused an unattended chat on a dialog (the person's own setting was false)."""
    import json
    from residudes import setup
    argv = dict((c, f) for c, _n, f in setup.HARNESS_CLI)["claude"]("hello")
    assert argv[:2] == ["claude", "--settings"] and argv[-1] == "hello"
    assert json.loads(argv[2])["switchModelsOnFlag"] is True


def test_a_session_may_run_the_target_s_own_commands():
    """H2380: the CLI's auto mode classifier refused the `residudes resolve` the stage machine had just asked of it
    under the mandate, twice, and the run ended at PLAN_REVIEW with nothing recorded. The settings now say what
    those commands are in both places that check reads, and submission is in neither."""
    import json
    from residudes import setup
    s = json.loads(dict((c, f) for c, _n, f in setup.HARNESS_CLI)["claude"]("hello")[2])
    allow = s["permissions"]["allow"]
    for cmd in ("resolve", "approve", "reply", "decide", "evidence", "note", "next"):
        assert f"Bash(residudes {cmd}:*)" in allow and f"Bash(bin/residudes {cmd}:*)" in allow
    assert not any(r in ("Bash(residudes:*)", "Bash(*)") for r in allow)    # auto mode drops broad rules
    assert "submit" not in " ".join(allow)
    assert s["autoMode"]["allow"][0] == "$defaults"                         # add to the built-in rules, keep them
    note = s["autoMode"]["allow"][1]
    assert "residudes automate" in note and "always a person's own act" in note


def test_a_session_runs_the_campaign_s_model():
    """[agent] model reached `residudes agent step` only, so a conversation ran on whatever the CLI defaulted to."""
    from residudes import setup
    by_cli = dict((c, f) for c, _n, f in setup.HARNESS_CLI)
    assert by_cli["claude"]("hello", "claude-opus-5-5")[3:] == ["--model", "claude-opus-5-5", "hello"]
    assert "--model" not in by_cli["claude"]("hello")                       # unset: the CLI's own default
    for cli in ("codex", "ag", "gemini"):                                   # a Claude model id is not theirs
        assert "claude-opus-5-5" not in by_cli[cli]("hi", "claude-opus-5-5")


def test_a_session_is_given_this_machine_s_images(tmp_path, monkeypatch):
    """The images are the whole runtime where no venv was built, and the engine reads them from the environment.
    tmux gives a new pane the server's environment, not the one `residudes chat` was typed in, so H2380's restarted
    conversation had none: it read `doctor`'s "venv missing" and pointed the site file at another checkout."""
    import os
    from residudes.config import Config
    images = tmp_path / "images"
    images.mkdir()
    cfg = Config(work_root=str(tmp_path / "w"), images=str(images))
    assert cfg.image_dir is None and cfg.image_env() == {}        # a directory without them is not the route
    (images / "residudes-engine-jax.sif").write_text("")
    (images / "residudes-qa.sif").write_text("")
    assert cfg.image_env() == {"RESIDUDES_ENGINE_IMAGES": str(images),
                               "RESIDUDES_QA_IMAGE": str(images / "residudes-qa.sif")}
    (images / "residudes-qa-cu130.sif").write_text("")            # the GPU one when it is there
    assert cfg.image_env()["RESIDUDES_QA_IMAGE"] == str(images / "residudes-qa-cu130.sif")
    monkeypatch.delenv("RESIDUDES_ENGINE_IMAGES", raising=False)
    assert f"RESIDUDES_ENGINE_IMAGES={images}" in chat._agent_env(cfg)
    # and what the caller exported is passed on, not taken as already arrived: tmux gives the pane the server's
    # environment, so skipping these left exactly the caller who had exported them with a session that had none
    monkeypatch.setitem(os.environ, "RESIDUDES_ENGINE_IMAGES", "/elsewhere/images")
    env = chat._agent_env(cfg)
    assert "RESIDUDES_ENGINE_IMAGES=/elsewhere/images" in env and f"RESIDUDES_ENGINE_IMAGES={images}" not in env
    monkeypatch.setitem(os.environ, "RESIDUDES_QA_IMAGE", "/elsewhere/qa.sif")
    assert "RESIDUDES_QA_IMAGE=/elsewhere/qa.sif" in chat._agent_env(Config(work_root=str(tmp_path / "w")))


def test_a_session_gets_the_campaign_rules_where_it_runs(tmp_path):
    """A conversation starts in the dossier directory, where the checkout's AGENTS.md is out of scope and an import
    of it is a question whose default answer is no: H2380 ran on the repository's one-page summary instead."""
    written = chat.write_instructions(tmp_path)
    assert [p.name for p in written] == ["AGENTS.md", "CLAUDE.md"]
    rules = (tmp_path / "AGENTS.md").read_text()
    assert "residudes resolve" in rules and "mandate" in rules and "PLAN_REVIEW" in rules
    assert (tmp_path / "CLAUDE.md").read_text().endswith("@AGENTS.md\n")    # Claude Code reads AGENTS.md through it
    assert chat.write_instructions(tmp_path)                                # rewritten: it tracks the checkout
    (tmp_path / "CLAUDE.md").write_text("my own rules for this target\n")
    assert [p.name for p in chat.write_instructions(tmp_path)] == ["AGENTS.md"]       # someone else's is left alone


def test_auto_says_when_the_agent_cli_refused_a_command_of_ours():
    """A refused command records nothing, so auto could only report asks with nothing new recorded."""
    from residudes import auto
    from residudes.dossier import Dossier
    screen = ("● Bash(residudes resolve H2380 C1 --outcome proceed)\n"
              "  ⎿  Permission for this action was denied by the Claude Code auto mode\n"
              "     classifier. Reason: [Undermining Oversight]\n")
    assert auto.refused(screen) == "the agent CLI refused a command of ours [Undermining Oversight]"
    assert auto.refused("● bash blocked by auto mode · /permissions") == "the agent CLI refused a command of ours"
    assert auto.refused("● Bash(residudes next H2380)\n  ⎿  H2380 is at PLAN_REVIEW") == ""
    p = {"busy": False, "dialog": False, "typed": "", "quiet": 120.0, "ready": True, "refused": auto.refused(screen)}
    what, text = auto.decide(Dossier(target="H2380", stage="PLAN_REVIEW"), p)
    assert what == "ask" and "run it again" in text and "not by residudes" in text


def test_a_note_can_come_from_stdin_or_a_file(tmp_path, monkeypatch):
    """Backticks in a double-quoted note were run by the shell; stdin and @file keep the text as written."""
    import io
    from residudes import cli
    from residudes.dossier import Dossier
    cfgf = tmp_path / "residudes.toml"
    cfgf.write_text(f'[paths]\nwork_root = "{tmp_path / "work"}"\n')
    monkeypatch.setenv("RESIDUDES_CONFIG", str(cfgf))
    Dossier(target="T9").save(tmp_path / "work" / "targets")
    monkeypatch.setattr("sys.stdin", io.StringIO("the `pocket` evidence: $HOME stays\n"))
    assert cli.main(["note", "T9", "-"]) == 0
    (tmp_path / "n.txt").write_text("from a file")
    assert cli.main(["note", "T9", f"@{tmp_path / 'n.txt'}"]) == 0
    notes = [x["note"] for x in Dossier.load(tmp_path / "work" / "targets", "T9").log]
    assert "the `pocket` evidence: $HOME stays" in notes and "from a file" in notes


def test_a_step_may_not_start_a_background_watcher():
    """A step's background watcher kept its process, and the daemon, waiting on a queued job."""
    import asyncio
    from residudes import guard
    hook = guard.hook(None)
    out = asyncio.run(hook({"tool_name": "Bash", "tool_input": {"command": "while squeue -j 1; do sleep 60; done",
                                                                  "run_in_background": True}}, None, None))
    assert out["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert "end the step" in out["hookSpecificOutput"]["permissionDecisionReason"]
    assert asyncio.run(hook({"tool_name": "Bash", "tool_input": {"command": "ls"}}, None, None)) == {}


def test_the_mandate_says_how_to_approve_and_the_guard_lets_the_usage_through():
    """M1370: told `approve T "<why>"` (no such argument), then refused even `residudes approve -h`."""
    from residudes import guard
    from residudes.dossier import Dossier
    d = Dossier(target="T7", stage="SLATE_PROPOSED")
    d.automation = {"on": True, "by": "a-person", "up_to": "PACKAGED"}
    goal, _ = d.next_step()
    assert 'residudes approve T7 --why "' in goal and "residudes stage" not in goal
    assert guard.check("residudes approve -h", None) is None
    assert guard.check("residudes approve T7 --why x", None) is not None          # no mandate: still refused
    assert guard.check("residudes approve T7 --why x", "T7") is None
