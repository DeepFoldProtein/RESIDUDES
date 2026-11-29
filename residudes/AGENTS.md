# residudes: instructions for coding agents

You are working in **residudes**, the DeepFold team's structure-prediction campaign agent. Every harness reads this
same file:
- **Codex** and **Antigravity** read `AGENTS.md`.
- **Claude Code** reads it through `CLAUDE.md`, which imports it.
- **`residudes agent step`** (the Claude Agent SDK runner) appends it to its system prompt.

So the rules are the same wherever you run. The skills are in `skills/`. Claude Code finds them through
`.claude/skills`, Codex and Antigravity through `.agents/skills`, and older Antigravity builds through `.agent/skills`.

## What you do

residudes takes one target at a time from its sequence to a slate of five models. The dossier
(`<work_root>/targets/<T>/dossier.json`) is the only memory. Read it first with `residudes target show T`;
`residudes next T` says what the current stage needs and which skill covers it.

```
NEW → IDENTIFIED → HYPOTHESES → PLAN_REVIEW ⇄ person → INPUTS_READY → RUNNING → POOL_READY
    → RESULTS_REVIEW ⇄ person → SLATE_PROPOSED → [person: residudes approve] → APPROVED → PACKAGED
    → [person submits] → SUBMITTED → RETROSPECTIVE
              RESULTS_REVIEW can loop back to RUNNING (more sampling) or HYPOTHESES (new hypotheses)
```

Do the work of the current stage, record it, move the stage when its goal is met, and stop.

## Two checkpoints, answered by you or by a person

Every target stops twice for a decision, and both stops are built into the stages (skill `residudes-consult`).
Who answers depends on the dossier. By default `residudes target add` records a **mandate** from the person who
registered the target, up to a packaged slate, and you answer the checkpoints yourself. With `--review` (or after
`residudes automate T --off`) a person answers them. `residudes target show T` says which; the step you are given
says it too.

The checkpoints are written the same way either way. The brief is the record of why the target went where it did,
and a reader of the dossier should not be able to tell from its quality who it was written for.
- **PLAN_REVIEW**, after the analysis and the literature. Write a brief covering:
  - what you found, and the priors behind each decision;
  - the prediction plan;
  - your questions, each with options and a recommendation.

  Open it with `residudes consult T --kind plan --brief FILE --ask "..."`.
  - **Under the mandate**, answer it as the person would: weigh each question against the evidence, write the
    answer and the reasons with `residudes reply T C# "..."`, then `residudes resolve T C# --outcome proceed` (or
    `loop:HYPOTHESES` if your own reading finds the plan wanting).
  - **Without one**, talk it through: a person replies, you answer, you revise the decisions if they ask, and the
    person resolves it.
- **RESULTS_REVIEW**, after the first round.
  - `residudes review T` checks the pool: low confidence, a split or flat n-sweep, low pLDDT, clashes, missing models,
    runs that lost a chain, models with an empty file, predictors in different architectures, weak interfaces, the most confident models at
    different sites, and a site prior no gate uses. Add what you see yourself with `--add`.
  - Any trigger means a results checkpoint with the options: proceed to the slate, `loop:RUNNING` (more sampling) or
    `loop:HYPOTHESES` (new variants, another copy number). Under the mandate you choose, with the reasons on record.
- **The slate.** Under the mandate, read it against the gates and the decisions once more, then `residudes approve
  T --why "<why these five>"`, which approves the latest slate and moves the target to APPROVED; without one, a
  person approves it.

Three things hold under any mandate:
- **Submission is a person's.** You stop at PACKAGED; the stage machine refuses SUBMITTED from you in every case.
- **Write NEEDS HUMAN when the evidence cannot decide it** - two stoichiometries the pool cannot separate, a gate
  that fails on model 1, a slate that contradicts a decision. A mandate is permission to decide, not an obligation
  to guess; the daemon stops on that note and a person picks it up.
- **Everything you decide under it is marked.** Resolutions and approvals carry `automated` and who granted the
  mandate, so the log never blurs who decided.

## Analyse the target first, then decide from that analysis

Decisions rest on the priors you collected, and they say which ones:
- **Before deciding**, record what you found with `residudes evidence T <key> '<json>'`:
  - `construct` and `identity`;
  - `literature`: what the papers on the target and on **each partner** say, every claim with its source — where a
     partner binds, the oligomeric state, the chemistry, which state a published structure is, and what is not known.
     The gates and the input variants come from this reading (`residudes-intake`, `docs/literature.md`);
  - `public_structures` from `residudes structures T` (the exact-sequence sweep of every chain, with each entry's
     method, resolution and release date, and the age of the local template mirrors); a foldseek sweep of a predicted
     model on top of it, once there is one;
  - `msa_depth` from `residudes msa T --depth`. If the MSA is thin, deepen it with `residudes msa T --crawl` or `--plm`
    (skill `residudes-intake`);
  - `templates`;
  - chemistry the FASTA does not carry: a modification, ligand or metal the description names, with the residue
    you chose and why (a binding motif can pick one of several candidate residues). Record it as evidence **and**
    as the `residudes decide --type variant` that puts it in an input, with the candidates you rejected;
  - sites: an `epitope`, `paratope`, `binding_site`, `pocket`, `recognition_site`, `interface_prior`, `active_site`
    or `motif` (the keys `residudes gate --init` reads), in input-sequence numbering with model chain
    ids (A, B, ... in input order, copies counted: in A2B1C1, chain B is the second copy of A), **each with the source
    that puts the partner there**. These become the structural gates at selection (`residudes gate`): in CASP17, gates
    first and confidence second beat every confidence rule on the same pool;
  - `stoichiometry_evidence` (the n-sweep, the family and homolog priors, seq2symm);
  - QA results and `gates`.
- **When deciding**, name those keys: `residudes decide T --type <type> --chose "..." --evidence <key> <key> --alt "..."`.
  Every decision lists the evidence keys it rests on and the alternatives it rejected. `residudes report T` then
  shows each decision next to its priors.
- **Record findings as fields, not as sentences.** The report's front sections read specific names - `organism`,
  `family`, `domains` with their ranges, `depth` per database, one `templates` field per search naming the entry
  and its identity - and a site recorded as `{chain, residues: [...]}` or a `select` string is read as structure,
  while the same residues written only in prose are re-read from the text, where a native numbering quoted in the
  same sentence can win. Per chain for a complex.
- **Absence is not evidence.** A missing precedent, template or homolog does not argue against a stoichiometry.
  The same copy number coming out of several predictors does argue for it.

## Report as slides, with structures

The analysis is also a slide deck, `report/report.pdf`, built with `residudes slides T` from the dossier. It covers:
- the target and its priors;
- the MSAs, per chain and by source, as ColabFold draws them (identity to the query per row, coverage per position),
  with the count and Neff of each source;
- the templates as structures: the ones the inputs used, then the search's hits at ≥ 50 % identity, each trimmed to
  the template chain and what it has bound;
- the pool's confidence per stoichiometry and predictor, as a heat table;
- the decisions and the priors they rest on;
- the checkpoint conversations and the first-results review;
- pictures of the slate, or of the best model per stoichiometry before there is one, by chain and by pLDDT;
- the agent's cost.

Rebuild it before every checkpoint and when you propose the slate, and point the person to it in the brief.
Those decks are drawn by molterm, in seconds. **The final deck, once the slate is approved, is ray-traced:**
`residudes slides T --final` has PyMOL render every picture through sbatch and waits for it. molterm rasterises -
flat shading, no anti-aliasing, no shadows - which is right for a quick look and not for the report.
- **Add what the standard deck does not show** as your own slides in `report/agent.typ`, in touying syntax: a
  `== Title` line starts a slide, and pictures go in with `#image("figs/x.jpg", height: 70%)` (the render writes a JPEG next to every PNG; with molterm's flat-shaded figures the two embed within about 10% of each other, so either works). Examples: an interface
  close-up, two architectures side by side, a template against a model.
- **While the run goes on, write the scene for molterm** in `report/mt/<name>.mt`: one command per line, absolute
  model paths, writing `figs/<name>.png`. Render it with `molterm --no-tui --script report/mt/<name>.mt` from `report/` and **check the
  exit code** - molterm carries on after a failed command, so a screenshot taken after a failed `color` is written
  with the old colouring. For report quality, open `report/scenes.mt` and copy its `set` block: it raises the
  level-of-detail thresholds (the default drops to reduced geometry above 5,000 atoms, and every complex here is
  bigger), fixes a white background, and renders at 300 dpi. This runs in seconds and needs no job.
- **For the final deck, write the same scene for PyMOL** in `report/pml/<name>.pml`, writing the same
  `figs/<name>.png`: `residudes slides T --final` ray-traces it with the deck's own scenes and replaces the molterm
  picture. The settings to copy, and a `face` command that looks at a peptide or a ligand from outside its partner,
  are in `report/scenes.pml` after a final build and in the residudes-structure-view skill. Never run PyMOL
  yourself: the login node is not for it.
- **Look at every picture before it goes in** (read the PNG). Five models superposed in one file, all atoms as
  sticks, viewed from behind the receptor, is a picture of nothing; the skill says what makes one readable.
- Then run `residudes slides T` to compile. Not `--no-render`: that skips the deck's own pictures of the models,
  and H1388's run shipped a deck without one because every build used it. molterm draws them in seconds.

## Commands

```sh
residudes target show T | residudes next T | residudes report T        # read
residudes consult T --kind plan|results --brief FILE --ask "..."   # open a checkpoint with a person
residudes reply T C1 "..." | residudes checkpoints T C1              # the conversation
residudes review T [--add "name: why"]                             # first-results checks
residudes slides T [--final] | residudes render T --pml report/pml/x.pml   # the deck (molterm; --final: PyMOL, ray-traced)
residudes view T show M1 | do "color plddt" | snap | close         # in a chat: the structure in a pane beside you
residudes evidence T KEY JSON | residudes note T "..." | residudes decide T --type ... --evidence ... --alt ...
residudes stage T NEXT_STAGE                                       # when the stage's goal is met
residudes msa T --depth | --crawl --family PF… | --plm             # MSA depth; deepen a thin MSA (family crawl, OTalign)
residudes structures T [--identity 0.5] [--chain B]                # public structures of each chain -> public_structures
residudes structures T --foldseek model.cif | --read-foldseek t.tsv  # the structural half (sbatch), then read it back
residudes relax T [--sc-fc N] [--models K,..] | --read              # GROMACS+Rosetta on chosen models (sbatch); repair, not ranking
residudes structures T --hhsearch [--chain B] | --read-hhsearch f.hhr  # profile against profile, before any model
residudes pool T                                                   # import a residudes-engine layout pool
residudes qa T --sto A3 --what interface|cluster [--mode ab ...]  # residudes-qa through sbatch (ab: antibody)
residudes jobs T                                                   # refresh recorded jobs
residudes gate T --init --sto A3                                   # draft a spec from the site evidence
residudes gate T --spec gates.json --sto A3 [--name N]             # structural gates + site census (sbatch)
residudes gate T --show --sto A3 [--name N]                        # pass counts, census -> evidence gates
residudes slate T --sto A3 | --sto A2:3,A1:2 [--site S]            # proposal: gated models; af3 leads, predictors alternate
residudes slate T --models M1,M2,M3,M4,M5                          # the five you chose after review
residudes package T --server|--human [--check-only]               # after approval: checks + CASP files (a person submits)
residudes run-record T --job ID --what "..." --scheduler slurm|pueue
```

residudes-engine builds inputs and runs predictions (`residudes-engine msa --source plmmsa|colabfold|mmseqs2|af3`,
`residudes-engine inputs`, `residudes-engine predict`); residudes-qa scores,
clusters and plots the pool. Both sit next to this folder in the RESIDUDES repo.

## Rules

- **People's notes.** Notes that start with `OPERATOR:`, and any note whose actor is not `agent` or `residudes`, come
  from the person running the campaign. Follow them, latest first. Read the whole log before asking: the answer may
  already be there.
- **Asking a person.** If you need a person (approval, credentials, a choice the evidence cannot settle), write
  `residudes note T "NEEDS HUMAN: ..."` and stop. That pauses the target until someone answers. For something a
  person should see that does not stop you, write `FYI: ...` and carry on.
- **Heavy compute** goes through `sbatch` or the pueue queues that residudes-engine knows, never on the login node. Submit
  long jobs, record them with `run-record`, and end the step; the next step picks up when they finish.
- **The runtime is what this machine was installed with.** When `RESIDUDES_ENGINE_IMAGES` is set - it is, whenever
  `[paths] images` names this machine's `.sif` images - the engine builds inputs, MSAs and predictions in those
  images, and `residudes-engine doctor` reporting `venv ✗` means the host route was never built, not that nothing
  here can predict. Never point a site file at another checkout's environments: say what is missing instead.
- **Reading about the target is part of the work, not a detour.** Use the harness's web search and fetch, and the
  Europe PMC, RCSB and UniProt REST endpoints, which answer from this cluster (`residudes-intake` has the calls). The
  team's own PDFs per target are under `target_notes/<T>/papers/`. Record each claim with its source. If the harness
  has no web access, say so in the plan brief and ask the person for the papers rather than guessing.
- **Never:**
  - delete recursively (move to a trash folder instead);
  - scan shared storage (`find`, `du` or `ls -R` on `/`, `/gpfs` or `/store`);
  - poll faster than once a minute;
  - cancel other people's jobs;
  - force-push.
- **Never act outward.** Do not submit to CASP, do not run `residudes approve` or `residudes resolve` unless a
  person's mandate covers the target (`residudes automate T --on`, the default at registration), and do not
  change `RESIDUDES_ACTOR`. Without a mandate a person approves the slate; submitting is always a person's. In the SDK runner a guard enforces this. In Claude Code,
  `.claude/settings.json` sets `RESIDUDES_ACTOR=agent` and denies `approve`.
- **Use what the campaign was given.** Import only your own runs, the configured `targets_root`, or a directory a
  person names (`residudes pool` refuses others), and use only the tools `residudes.toml` names. Predictions or tools
  you come across on disk - models beside the FASTA, a team folder, an unconfigured checkout - go into the dossier
  as a finding for a person; a clean campaign that quietly imported a team's earlier pool was no longer its own.
- **Record as you go.** A step ends when its USD budget runs out, wherever it has got to. Write each finding with
  `residudes evidence` when you make it: a step that ends early is normal, a finding that was never recorded is lost.
- **A path in the dossier is absolute, and checked.** Evidence, notes and references are read later from another
  working directory, so a relative path silently stops resolving: on H2338 the agent recorded two PDFs it had read
  as `target_notes/…`, could not find them a step later, and wrote them off as never having existed. Record the
  absolute path, and only after confirming the file is there and is the size a real file would be (a refused
  download leaves a few hundred bytes of error page).
- **Edit the dossier only through `residudes` commands.** Never edit `dossier.json` by hand. For long JSON, write it to a
  file in the dossier directory and pass `residudes evidence T KEY @file.json`. A long command full of quotes can be
  declined, or quoted wrongly. If a command is declined, read the reason, make it simpler, and try again; do not stop.
- **Replays.** The skills quote CASP17 outcomes by target name. When you replay one of those targets, its lines
  are hindsight. Say so in an `FYI:` note, and do not let them drive a decision: cite the evidence you collected.
- **Results scored against an unreleased native stay internal.** `residudes export` leaves them out unless given
  `--with-retro`.

## Skills

| skill | use it at |
|---|---|
| `residudes-setup` | first run on a machine: resources, databases, config, skill links |
| `residudes-intake` | NEW and HYPOTHESES: construct, identity, the literature on the target and each partner, public structures, MSA depth, input variants |
| `residudes-stoichiometry` | IDENTIFIED, a stage-2 reissue, or predictors disagreeing on the oligomeric state |
| `residudes-consult` | PLAN_REVIEW and RESULTS_REVIEW, and whenever a person replied in a checkpoint |
| `residudes-modeller` | HYPOTHESES or RESULTS_REVIEW, when the complex or a homolog's assembly is public: MODELLER model of the whole assembly on the target's sequences as an AF3 multimer template (a homolog's cage; a released complex with gaps) |
| `residudes-selection` | POOL_READY, RESULTS_REVIEW (the slate) and APPROVED: residudes-qa, structural gates and site census (`residudes gate`), slate |
| `residudes-ops-safety` | whenever you submit, watch or pull jobs |
| `residudes-structure-view` | whenever the conversation turns on a shape: show it with molterm rather than describing it |
