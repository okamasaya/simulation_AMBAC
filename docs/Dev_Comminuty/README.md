# AMBAC — English articles for developer communities

English versions of the Zenn posts (Japanese originals live in `articles/` and `books/`).
Images are referenced from the repository's `images/ambac/` folder with absolute GitHub raw URLs,
so these files can be pasted into dev.to, Qiita (English), Medium, Hashnode, etc.

| # | English file | Japanese original (Zenn) | Status |
|---|---|---|---|
| 1 | [01_overview.md](01_overview.md) | `articles/ambac-overview-gundam-physics.md` | done (links TODO) |
| 2 | [02_what_we_did_and_next.md](02_what_we_did_and_next.md) | `articles/ambac-what-we-did-and-next.md` | done (links TODO) |
| 3 | [03_side_story_bar_iphone_imu.md](03_side_story_bar_iphone_imu.md) | `articles/ambac-bangai-bar-iphone-imu.md` | draft (experiment not done) |
| 4 | [04_sf_commentary.md](04_sf_commentary.md) | `articles/ambac-sf-kosho-mook.md` (from `report/mook/mook.tex`) | done (links TODO) |
| 5 | [05_side_story_triple_axel_arms.md](05_side_story_triple_axel_arms.md) | `articles/ambac-bangai-triple-axel-arms.md` (side stories 03–08, docs/16–22) | done (links TODO) |
| 6 | [06_stopping_is_the_key.md](06_stopping_is_the_key.md) | `articles/ambac-stopping-is-the-key.md` (stages 31–35, side stories 09–10, docs/23–29) | done (links TODO) |
| 7 | [07_side_story_fiction_inertia.md](07_side_story_fiction_inertia.md) | `articles/ambac-bangai-fiction-inertia.md` (side story 11, docs/30) | done (links TODO) |
| — | (book, 14 chapters) | `books/ambac-cpu-simulation/` | not translated yet |

## Progress log (so work can resume after a context reset)

- 2026-11-26: started. Plan: (1) new Zenn article from the mook (SF commentary), (2) English versions of articles 1–4 in this folder. The book is not translated in this pass.
- 2026-11-26: done — Zenn `articles/ambac-sf-kosho-mook.md` (new), English `01_overview.md`.
- 2026-11-26: done — English `02_what_we_did_and_next.md`.
- 2026-11-26: done — English `03_side_story_bar_iphone_imu.md` (draft).
- 2026-11-26: done — English `04_sf_commentary.md`. Remaining: cross-links (need Zenn user name), book translation (not started).
- 2026-11-28: done — Zenn `articles/ambac-bangai-triple-axel-arms.md` and English `05_side_story_triple_axel_arms.md` (triple axel arms, from full paper v9 sec:axel and letter_axel). Generic athlete model, not a specific skater; UC-AutoMaiL used only for the arm-raise schedule search.
- 2026-11-30: done — Zenn `articles/ambac-stopping-is-the-key.md` and English `06_stopping_is_the_key.md` ("stopping is the key", from full paper v10 and `report/letter/letter_stop.tex`).
- 2026-11-30: done — Zenn `articles/ambac-bangai-fiction-inertia.md` and English `07_side_story_fiction_inertia.md` (side story 11: ν-Asurada lifting turn and the D-LIVE!! monorail landing, docs/30).
- Cross-links between posts are still `TODO` until the Zenn user name / dev-community URLs are known.

## Translation notes

- Keep numbers exactly as in the Japanese originals (they come from `data/`).
- Calibration numbers use the corrected values (docs/13): the "~2 %" bias came from the virtual robot's first-order integrator (`implicitfast`); with RK4 the per-trial scatter is 1.2–1.4 % and the bias is not significant.
- Gundam references: *Mobile Suit Gundam* (1979), *Mobile Suit Zeta Gundam* (1985), *Gundam Century* (1981). Keep the Gundam framing as motivation; the technical content is the backbone.
