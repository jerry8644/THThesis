# Related-Work Scan: IMU Gait Events / Phase / “Event Proxies” (local-PDF-backed)

This note is the “hub” for Phase2D-related work.

The core rule for this repo: **we only cite strongly when we can actually read the paper** (local PDF). If we only have metadata/landing pages, we label it explicitly as such.

## What we have locally (so we can really read)

- Curated shortlist (with DOI URLs): `/Users/jerry/Desktop/THThesis/results/related_work/related_work_recent_curated_shortlist_title_only.md`
- Local PDFs (numbered): `/Users/jerry/Desktop/THThesis/papers/manual/`
- PDF audit (shortlist ↔ numbered PDFs, catches mis-numbering): `/Users/jerry/Desktop/THThesis/results/related_work/related_work_pdf_audit.md`
- Paper intake index (PDF ↔ intake summary/preview): `/Users/jerry/Desktop/THThesis/results/related_work/related_work_paper_intake_index.md`
- Fast digest (key numbers + how our method differs): `/Users/jerry/Desktop/THThesis/results/related_work/related_work_fast_digest.md`
- Exclusions / manual verification:
  - Drop list (not used in thesis): `/Users/jerry/Desktop/THThesis/configs/related_work_drop_list.txt`
  - Manual-OK list (PDF correct but DOI not extractable): `/Users/jerry/Desktop/THThesis/configs/related_work_manual_ok.txt`

## Recent (2024–2026) nearest neighbors (quick list)

See the filled table (local-PDF-backed):  
`/Users/jerry/Desktop/THThesis/Thesis/20_Research_Phase/50_RelatedWork/RelatedWork-Recent-2024-2026-Curated.md`

## How this connects to our Phase2D thesis claim (the “research delta”)

Most gait-event papers answer:
- “Given a labeled definition of IC/TC (or phase), how accurate is detection vs force plates/insoles/OMC?”

Our Phase2D/Phase3 framing answers:
- “Without labels, how do we **falsify** candidate event generators so only robust, non-coincidental, learnable proxies remain?”

Concrete deltas we’ve been using to avoid “trial-and-error engineering”:
- **Null-calibrated falsification** (multi-seed null distribution; conservative tails P99/P05).
- **Cross-speed / condition invariance as a gate** (not just a plot).
- **Cadence sanity checks** (IPI monotonicity: slow > normal > fast).
- **Learnability gate** before committing to complex Phase3 training.

Living references for these deltas:
- `/Users/jerry/Desktop/THThesis/Thesis/20_Research_Phase/50_RelatedWork/RelatedWork-Design-Deltas-and-Pitfalls.md`
- `/Users/jerry/Desktop/THThesis/Thesis/20_Research_Phase/30_Phase2/Phase2D/Phase2D-Decision-Thresholds-and-Justifications.md`
- `/Users/jerry/Desktop/THThesis/Thesis/20_Research_Phase/50_RelatedWork/Novelty-Check-Against-RelatedWork.md`

## Background anchors (older but foundational)

These are useful for “what the field typically does”, but not our novelty:
- Taborri et al. (Sensors 2016), systematic review of gait partitioning methods. https://doi.org/10.3390/s16010066
- Zijlstra & Hof (Gait & Posture 2003), trunk accelerations encode repeatable gait structure. https://doi.org/10.1016/S0966-6362(02)00190-X
