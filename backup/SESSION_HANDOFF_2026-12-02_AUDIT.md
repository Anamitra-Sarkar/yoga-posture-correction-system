# Session handoff: plagiarism check, README refresh, report 4.2, Opus audit (2026-11-26 to 2026-12-02)

READ THIS FIRST when resuming AsanaAI work. Older context: `SESSION_HANDOFF_2026-11-04_MENTOR_PACK.md` (mentor pack, HF cards) and `SESSION_HANDOFF_2026-10-07_PAPER_REPORT.md` (paper/report).

## 1. State of everything (verified)
* Repo `main` = `85c4967` (pushed, clean except the UNTRACKED folder `backup/audit_opus_2026-12-02/`). Only branch is `main`.
* Live: Space `Arko007/yoga_pose` redeployed from 85c4967; `bash backup/verify_live.sh` last run 2026-11-26: 0 failed, cascade active (Tree frame -> tree_pose, gate open). Not re-run on 2026-12-02 (nothing deployed since).
* Hugging Face (Arko007 only; token file `/home/anamitra/Downloads/API_Keys_and_Secrets/hf_token`; never the cached bhumika login):
  - `Arko007/yoga-posture-models`: card refreshed, plus NEW `asanaai_research_paper.pdf` (current paper, sha256 verified; old `ieee_research_paper.pdf` kept). 24 files, no weights touched.
  - Cards written/refreshed (sources in `planning/hf_cards/` and `planning/kaggle_transfer/README_{dataset,models}.md`): Yoga-1M, Yoga-650k (NEW), yoga-dataset-raw (rewritten; licence changed from creativeml-openrail-m to research-only), yoga-skeleton-rebuilt (status note), asanaai-conference-runs (private, NEW). Yoga-650k viewer was still "busy" when last checked; user said "its running".
* Root `README.md` = Space README (hf_sync copies it; editing it redeploys the Space).
* Paper `paper/asanaai_research_paper.pdf` 10 pp; report `report/asanaai_project_report.pdf` 24 pp (new section 4.2 "How each model used the frames", exact counts 80,136 / 420,722 / 705,533; gate rows 39,962 + 11,988 + 84,556 = 136,506).
* Stale backend comments fixed (comment-only), 42 related tests passed then.
* Plagiarism check (no Turnitin access): 8 exact-phrase web searches found nothing; 8-gram overlap of report with own files 10.6% (paper 8.2%, public docs/cards 2.6%, architecture 0.6%). Mentor will run the official check; user said he will report back. NEVER upload the report to free online checkers. AI-assistance disclosure is the user's/college's call.
* Names/authors confirmed by user: Anamitra Sarkar, Debjit Deb Barman, Adrija Ray Mondal, Tanima Samanta; supervisor Mr. Sujit Chakraborty. Citation format "Sarkar, A., ..." is standard; user joked about it, kept as is.

## 2. The Opus audit (read-only; nothing in the repo or any remote was changed)
Folder `backup/audit_opus_2026-12-02/` (UNTRACKED, do not commit unless the user says):
* `ASANAAI_AUDIT_REPORT.pdf` / `.md`: the full document I wrote (12 pp): method, summary, F1-F29 with evidence, triage table, order of work, verification evidence, coverage gaps.
* `OPUS_AUDIT_FULL.md` (raw agent report, both rounds + fix-risk blocks), `PAPER_NUMBER_TRACE.md`, `MY_VERIFICATION.md`, `codespace_run_script.sh`.
* Counts: 0 critical, 2 high, 11 medium, 12 low, 3 nit. Headline benchmark numbers all hold; reproduced by running the shipped models (namer 0.429/0.815, gate 0.796/0.226/3, cascade 0.789/0.208/7). Privacy claim holds; no secrets in git history; offline parity 0 mismatches; 108 backend tests pass; tsc/build/LaTeX OK.
* HIGH: **F1** hidden joints still affect the server form score (client sends 15 angles unmasked; only deviations/limb colours/cues masked; paper says "neither scored nor coached"; claim appears in paper abstract/s3/s6/figures, report, CASCADE.md, architecture doc, README:32,55). **F2** a joint cue is only possible for joints with a template (7 poses; warrior_2/plank can never fire; child/triangle/etc. never) -> generic "Maintain your posture"; report s8b:22 "17 of 19" overstates (F24).
* MEDIUM: F3 ("4 to 12" should be 4 to 13), F4 ("every sequence model" = 3 tested), F5 (0.82 is the 12-video subset), F6 (baselines capped per class, not "exactly" 136,506 rows), F10 (upward_dog/chaturanga/seated_forward drawn as correct: add the three ids to NO_BAND_POSES at index.tsx:229; NOT halfway_lift/standing_pose, they have bands), F11 (safety screen misses hi transliterations of push/stretch, "Go deeper into the stretch", "Strain a little harder", zero-width joiner in bn; do NOT add "deeper": the chair template contains it and test_every_reviewed_sentence_passes_the_screen would fail), F12 (open Groq spend, no rate limit), F13 (gate load failure permanent, UI never reads `cascade`), F19 (15 s standing calibration forgives errors toward standing angles in every pose), F24, F27 (npm: next 14.2.35, @capacitor/android 8.5.0 critical advisories).
* LOW/NIT: see the report (F7-F9, F14, F15-F18, F20-F21, F23 latency 967/1,266 ms has no source, F25-F26, F28 torch 2.1.2 pin, F29 Groq Preview model).

## 3. DECISIONS PENDING (user said: address tonight, 2 Dec, choosing what cannot break the working app)
1. Apply Group A (wording only: paper/report/docs/README) -> recommended yes.
2. Apply Group B (F10 one line in index.tsx; F11 zero-width strip + hi/bn transliterations; F18 comments; one backend push so the Space redeploys once) -> asked, not answered.
3. F12: unset GROQ_API_KEY on the Space? (product decision; cues become templates only) -> asked, not answered.
4. Group C stays OUT tonight: F1 code fix, F2 new templates, F19/F20 code, F13 retry, F17 CI gate, CDN pin, Next/torch upgrades, retraining baselines.

## 4. How to do tonight's work safely
1. Paper wording: edit `paper/sections/*.tex` (+ report/docs), rebuild: `cd paper && python3 make_refs.py && pdflatex asanaai_research_paper.tex` x2-3; same in `report/`. Check no undefined refs, page counts (paper 10, report 24).
2. Backend (F11/F18): run `python3 -m pytest backend/tests/test_safety_screen.py -q` first, then the full suite. Local RAM is 3.7 GB: use codespace `yoga-audit-7vwv64ggpp9qhp4v7` (2 cores, 8 GB, currently Shutdown, NOT deleted; conda Python 3.11 + torch==2.1.2 needed; `gh codespace start/ssh/stop`). Frontend: `npx tsc --noEmit` and `npm run build` in the codespace (npm ci ran there).
3. Branch -> merge to main -> push; wait for hf_sync (`gh run list --workflow hf_sync.yml`), then `bash backup/verify_live.sh` must say 0 failed. Rollback = revert the merge commit.
4. No Co-Authored-By trailer on commits (user rule). Do not commit the audit folder unless asked.

## 5. Constraints and preferences (still in force)
* No heavy local compute (3.7 GB RAM); codespace/Kaggle for CPU. Downloads only when explicitly allowed and small. Arko007 HF only. Never delete/replace HF model artifacts. Keep Kaggle creds dataset `asanaai-conf-creds`; never `kaggle kernels output`.
* Emojis: forbidden in papers/reports/PDF documents; the user allowed "a few professional emojis" in READMEs/cards only (headings).
* No fabricated numbers; verify before stating; render PDFs and look at them. Paper rules: final method only (no history/dates), bold only best-in-column.
* Subagent rules that worked: give the agent evidence-only rules (path:line + quote, VERIFIED/INFERRED/UNVERIFIED), read-only, no writes anywhere, codespace only for CPU; then re-verify its findings before relaying.

## 6. Tool gotchas hit
Brave Search scripted fetches get 429 (and Bing output is blocked as "query string data"); WebSearch exact-phrase queries work. Pandoc PDF cannot render Devanagari/Bengali (describe, do not quote). Editing README.md or backend/** redeploys the Space (no test gate). `python3 -I` hides user site-packages (huggingface_hub): run plain `python3` for HF scripts.

## 7. Other open items (not urgent)
* 3 bibliography entries not found by search (Vallabhaneni, Aggarwal, Srinivasakumar) and 21 unchecked: verify by hand before submission. Pose-to-Pose pages 6138-6147 vs index 6092-6101 (check the CVF page).
* Mentor's plagiarism/paper feedback still to come.
* Optional: re-measure round-trip latency (planning/live_check/replay_live.py) or reword.

---

## ADDENDUM 3 Dec 2026 (Opus fixer + re-verification; edits UNCOMMITTED in the working tree)

State: HEAD is still 688ebd8. 34 tracked files are modified and NOT committed or pushed; `backup/audit_opus_2026-12-02/` is untracked (it now also holds `FIX_REPORT_OPUS.md` and `REVERIFY_OPUS.md`). Read those two files for before/after text and evidence.

What was applied (16 fixes, from the agreed audit findings): wording fixes F1, F2/F24, F3, F4, F5, F6, F7, F8, F9, F10/F25, F11, F15, F19/F20 in paper, report, architecture doc, docs and README; code F10 (`frontend/src/pages/index.tsx` NO_BAND_POSES now also upward_dog, chaturanga, seated_forward), F11 (`backend/app/services/correction.py`: zero-width stripping in `_normalise` only, new Hindi/Bengali screen terms, English "strain"), comment/docstring fixes F14/F18. Tests (agent, codespace): backend 128 passed (108 before + 20 new), offline parity 0 mismatches, tsc and next build pass. Lead re-checks: `tests/test_safety_screen.py` 54 passed locally, py_compile ok, the "cannot fire" claim (warrior_2, plank, tree) re-derived from the band table. PDFs rebuilt: paper 10 pages, report 24, architecture doc 13.

Re-verification verdicts (Part 2): F27 no Next.js advisory applies (Pages Router on Vercel, no next/image, no middleware/rewrites/server actions); Capacitor 8.5.1 patch optional, later. F28 CVE-2025-32434 does not apply (weights_only=True only); LOW. F29 first audit right (retired 09/14/26, qwen3.8-27b is Preview). F26 first audit WRONG: official CVF page says pages 6138-6147, bib is right (lead confirmed by curl). F21 adding eslint config alone does not break the build, config plus eslint packages DOES (landing.tsx errors): no change. Groq: no test measures any benefit; no key = reviewed template; live check gave English paraphrased, Hindi identical to template.

STILL NEEDS THE USER: (1) go to commit + push (a push touching backend/ or README.md redeploys the Space, index.tsx redeploys Vercel; then run `bash backup/verify_live.sh`); no Co-Authored-By trailer; (2) Groq key: keep or unset (product decision, user asked whether it is needed at all); (3) F23 latency 967/1,266 ms has no source: re-measure with planning/live_check/replay_live.py or reword; (4) unused paper/fig_chart_policy.tex: leave or delete; (5) new Hindi/Bengali screen terms are not native-speaker reviewed (they only over-block paraphrases, harmless); (6) README/paper now say the 3 extra poses get neutral limbs, true only after the Vercel deploy of index.tsx.
