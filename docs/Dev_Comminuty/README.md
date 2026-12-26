# AMBAC — English articles for developer communities

English versions of the Zenn posts (Japanese originals live in `articles/` and `books/`).

**Position of the series (2026-12-06, revised)**: the three outlets split by reader. Zenn (Japanese) = research and
proof-of-concept stories; Qiita (Japanese) = introducing the package and how to use it; **dev.to (English) = both in one
series** (`AMBAC: Physical AI on a CPU`): the proof-of-concept log 01–17 now, the package articles later in the same series.
Stance until release: the package is planned for distribution and still being verified, so it is **not named** in posts;
comments and opinions are invited. Each article starts with the same "About this series" note saying so.

**English figures**: figures whose labels are Japanese have English versions `images/ambac/<name>_en.png`,
and these articles use them (Zenn keeps the Japanese originals). Make them again with
`python tools/make_en_figures.py` (redraws from the saved results in `data/`, no simulation is re-run;
the label translations are in `tools/figure_text_en.py`, and the tool stops if a Japanese label has none).

**Links between articles**: written as `(DEVTO_URL_01)` … in the drafts (`(ZENN_URL_01)` and `(QIITA_URL_01)` in the
Japanese ones). The real URLs live in one file, [`docs/article_urls.json`](../article_urls.json); see the posting steps below.
All articles also carry `series: "AMBAC: Physical AI on a CPU"`, so dev.to shows the series navigation by itself.

| # | English file | Japanese original (Zenn) | Status |
|---|---|---|---|
| 1 | [01_overview.md](01_overview.md) | `articles/ambac-01-overview-gundam-physics.md` | ready |
| 2 | [02_what_we_did_and_next.md](02_what_we_did_and_next.md) | `articles/ambac-02-what-we-did-and-next.md` | ready |
| 3 | [03_side_story_bar_iphone_imu.md](03_side_story_bar_iphone_imu.md) | `articles/ambac-03-bangai-bar-iphone-imu.md` | draft (experiment not done) |
| 4 | [04_sf_commentary.md](04_sf_commentary.md) | `articles/ambac-04-sf-kosho-mook.md` (from `report/mook/mook.tex`) | ready |
| 5 | [05_side_story_triple_axel_arms.md](05_side_story_triple_axel_arms.md) | `articles/ambac-05-bangai-triple-axel-arms.md` (side stories 03–08, docs/16–22) | ready |
| 6 | [06_stopping_is_the_key.md](06_stopping_is_the_key.md) | `articles/ambac-06-stopping-is-the-key.md` (stages 31–35, side stories 09–10, docs/23–29) | ready |
| 7 | [07_side_story_fiction_inertia.md](07_side_story_fiction_inertia.md) | `articles/ambac-07-bangai-fiction-inertia.md` (side story 11, docs/30) | ready |
| 8 | [08_beyond_limits.md](08_beyond_limits.md) | `articles/ambac-08-beyond-limits.md` (step 36, docs/31) | ready |
| 9 | [09_side_story_hammer_throw.md](09_side_story_hammer_throw.md) | `articles/ambac-09-bangai-hammer-throw.md` (side story 12, docs/32) | ready |
| 10 | [10_side_story_transam_vmax.md](10_side_story_transam_vmax.md) | `articles/ambac-10-bangai-transam-vmax.md` (side stories 13–14, docs/33–34) | ready |
| 11 | [11_side_story_hero_landing.md](11_side_story_hero_landing.md) | `articles/ambac-11-bangai-hero-landing.md` (side story 15, docs/35) | ready |
| 12 | [12_brake_allocation.md](12_brake_allocation.md) | `articles/ambac-12-brake-allocation.md` (step 37, docs/36) | ready |
| 13 | [13_tank_brake_and_waist.md](13_tank_brake_and_waist.md) | `articles/ambac-13-tank-brake-waist.md` (steps 38–39, docs/37–38) | ready |
| 14 | [14_side_story_kick_prep_hero_landing.md](14_side_story_kick_prep_hero_landing.md) | `articles/ambac-14-bangai-kick-prep-hero-landing.md` (side story 16, docs/39) | ready |
| 15 | [15_pose_from_photo_video.md](15_pose_from_photo_video.md) | `articles/ambac-15-pose-from-photo-video.md` (pose app: photo / video → pose, F231–F241) | ready |
| 16 | [16_space_attitude_by_arms.md](16_space_attitude_by_arms.md) | `articles/ambac-16-space-attitude-by-arms.md` (steps 40–42, 44, 45, docs/41–43, 45, 46) | ready |
| 17 | [17_ros2_realtime_to_maya.md](17_ros2_realtime_to_maya.md) | `articles/ambac-17-ros2-realtime-to-maya.md` (steps 43, 46–48, docs/44, 47–49) | ready |
| — | (book, 14 chapters) | `books/ambac-cpu-simulation/` | not translated yet |

## 投稿の手順（dev.to・Zenn・Qiita 共通、2026-12-25）

1. `python tools/article_export.py` を実行する。貼り付け用のファイルが `publish/devto`・`publish/zenn`・`publish/qiita` にできる
2. 表の順に投稿する。貼るのは `docs/` や `articles/` の下書きではなく、**`publish/` の側**（下書きには仮のリンクが残っている）
   - Zenn は Web の画面に貼る。`publish/zenn/` は本文だけで、画像は GitHub の URL になっている。題名・絵文字・トピックは `publish/zenn/00_題名とトピック.md` から画面の欄に入れる
3. 公開したら、その URL を `docs/article_urls.json` に入れて、もう一度 1 を実行する。URL のある記事だけがリンクになり、まだの記事は文字だけになる
4. 全部出し終えたら、先に出した記事を `publish/` の中身で上書きする（後の記事へのリンクが入る）

この道具は、題名の長さ、タグの数、画像の有無、仮のリンクの残りも点検する。サイトの画面での見え方は、投稿前のプレビューで確かめる。

- 3 本目（アルミ棒と iPhone）は、**測定が終わるまで出さない**
- Qiita は 01 → 02 → 03 の順（02 と 03 が 01 を前の記事として紹介している）
- どのサイトも `published: false` のまま置いてある。公開の操作は筆者がする
- サイトの側で直接直した所があれば、上書きする前に下書きへ写す

## Zenn の投稿順（2026-12-25）

`articles/` のファイル名の番号（`ambac-01-…` 〜 `ambac-17-…`）が、そのまま投稿の順番です。英語版の番号と揃えています。

| 順 | Zenn（articles/） | 中身 | 投稿 |
|---|---|---|---|
| 1 | `ambac-01-overview-gundam-physics.md` | 入口：AMBAC は効くのか、全体の現在地と今後（第一報） | 準備完了 |
| 2 | `ambac-02-what-we-did-and-next.md` | 本編：探索・モデル誤差・校正の結果、その後の進展 | 準備完了 |
| 3 | `ambac-03-bangai-bar-iphone-imu.md` | 番外編：アルミ棒と iPhone で実測 | **測定後**（それまでは飛ばして 4 へ） |
| 4 | `ambac-04-sf-kosho-mook.md` | ファン目線の SF 考証 | 準備完了 |
| 5 | `ambac-05-bangai-triple-axel-arms.md` | 番外編：トリプルアクセルの腕 | 準備完了 |
| 6 | `ambac-06-stopping-is-the-key.md` | 下半身と「止め方」 | 準備完了 |
| 7 | `ambac-07-bangai-fiction-inertia.md` | 番外編：リフティングターンとモノレール着陸 | 準備完了 |
| 8 | `ambac-08-beyond-limits.md` | 段階 36：関節の「限界の先」（余力の式・靭帯の形のストッパー） | 準備完了 |
| 9 | `ambac-09-bangai-hammer-throw.md` | 番外編 12：ロボットのハンマー投げで 85 m | 準備完了 |
| 10 | `ambac-10-bangai-transam-vmax.md` | 番外編 13・14：トランザムと V-MAX | 準備完了 |
| 11 | `ambac-11-bangai-hero-landing.md` | 番外編 15：ヒーロー着地 | 準備完了 |
| 12 | `ambac-12-brake-allocation.md` | 段階 37：止める動作の割り振り（パッケージの最初の部品） | 準備完了 |
| 13 | `ambac-13-tank-brake-waist.md` | 段階 38・39：戦車型の自然な止まり方と、ブレーキ中の腰 | 準備完了 |
| 14 | `ambac-14-bangai-kick-prep-hero-landing.md` | 番外編 16：龍騎の構え・キバの振り上げ・オールマイトの着地の境界条件 | 準備完了 |
| 15 | `ambac-15-pose-from-photo-video.md` | 写真・動画から姿勢を写して「立てるか」を判定する（ポーズアプリ） | 準備完了 |
| 16 | `ambac-16-space-attitude-by-arms.md` | 段階 40〜42・44・45：腕だけで、浮いたロボットを好きな向きに向ける | 準備完了 |
| 17 | `ambac-17-ros2-realtime-to-maya.md` | 段階 43・46〜48：ROS 2 で実時間に動かし、動きを Maya へ | 準備完了 |

ファイル名は Zenn の記事の slug（URL）になります。公開後に変えると URL が変わるので、公開した記事のファイル名は変えないこと。

## Progress log (so work can resume after a context reset)

- 2026-11-26: started. Plan: (1) new Zenn article from the mook (SF commentary), (2) English versions of articles 1–4 in this folder. The book is not translated in this pass.
- 2026-11-26: done — Zenn `articles/ambac-04-sf-kosho-mook.md` (new), English `01_overview.md`.
- 2026-11-26: done — English `02_what_we_did_and_next.md`.
- 2026-11-26: done — English `03_side_story_bar_iphone_imu.md` (draft).
- 2026-11-26: done — English `04_sf_commentary.md`. Remaining: cross-links (need Zenn user name), book translation (not started).
- 2026-11-28: done — Zenn `articles/ambac-05-bangai-triple-axel-arms.md` and English `05_side_story_triple_axel_arms.md` (triple axel arms, from full paper v9 sec:axel and letter_axel). Generic athlete model, not a specific skater; UC-AutoMaiL used only for the arm-raise schedule search.
- 2026-11-30: done — Zenn `articles/ambac-06-stopping-is-the-key.md` and English `06_stopping_is_the_key.md` ("stopping is the key", from full paper v10 and `report/letter/letter_stop.tex`).
- 2026-11-30: done — Zenn `articles/ambac-07-bangai-fiction-inertia.md` and English `07_side_story_fiction_inertia.md` (side story 11: ν-Asurada lifting turn and the D-LIVE!! monorail landing, docs/30).
- 2026-12-04: Zenn files renamed with order numbers (ambac-01 … ambac-07) to match the English numbering.
- 2026-12-04: dev.to rework — English-label figures (`*_en.png`, 11 figures from side stories 03–11, made by `tools/make_en_figures.py`) now used in 05–07; text brought up to December 2026 (steps up to 36, side stories up to 15, package + real-time calibrator plan, ROS2 on hold, UC-AutoMaiL 0.4.1a3 re-check) in 01, 02, 04, 05 and a short "after this article" section in 06; links to the book point to GitHub; links between articles use `DEVTO_URL_0N` placeholders; `series` added.
- 2026-12-06: brought up to date with step 37 (sharing out the braking, docs/36) and the packaging progress (Python reference core, draft spec, golden vectors, C++ core matching within tolerance, Maya prototype) in 01, 02 and the "after this article" section of 06; F log now F1–F193. Zenn 01, 02 and 06 got the same updates (06 gained a Japanese "この記事のあと" section mirroring the English one).
- 2026-12-06: repositioned as an R&D log toward the packaged toolkit (common "About this series" note, series renamed). The user had already fixed some links directly on dev.to; those fixes are not in this repo yet — sync them before pasting again.
- 2026-12-06 (later): back to one dev.to series (Zenn + Qiita content in English); the note now says the toolkit is planned for release, still being verified, unnamed, and asks for comments.
- 2026-12-25: refresh before posting. 01, 02 (both languages) and Qiita 01 brought up to step 49 and F273. Titles of 02, 06, 10, 14, 15 cut to 128 characters and tags of 01–04 to four (dev.to limits). Dead `https://zenn.dev/` links replaced; `docs/article_urls.json` and `tools/article_export.py` added. 06, 07, 13, 14, 15 now speak in the author's own voice. `ai_disclosure_level: some_ai` on every dev.to article, and a short AI statement in both 01 entry articles.
- 2026-12-25: the main movie of 06, 08, 11, 15 (both languages) and Qiita 02, 03 moved up to the introduction, with captions for readers who are new to the series.
- 2026-12-26: 17 (both languages) gained a section on the simulated slow PC (steps 50–52, F273–F277) and the gyro-bias result; 01, 02 and Qiita 01, 03 brought up to step 52 and F277.

## Translation notes

- Keep numbers exactly as in the Japanese originals (they come from `data/`).
- Calibration numbers use the corrected values (docs/13): the "~2 %" bias came from the virtual robot's first-order integrator (`implicitfast`); with RK4 the per-trial scatter is 1.2–1.4 % and the bias is not significant.
- Gundam references: *Mobile Suit Gundam* (1979), *Mobile Suit Zeta Gundam* (1985), *Gundam Century* (1981). Keep the Gundam framing as motivation; the technical content is the backbone.
- 2026-12-06: Zenn 08–11 added (step 36 beyond limits, side story 12 hammer throw, 13–14 Trans-Am and V-MAX, 15 superhero landing; detailed, all failures F142–F180 listed). English 08–11 added too (`bangai12_hammer_en.png` made; the other new figures already had English labels).
- 2026-12-06: Zenn 12 and English 12 (step 37, sharing out the braking, docs/36, F181–F193). New figure `sims/field37_figure.py` draws from data/field37 (Japanese + `_en`).
- 2026-12-07: Zenn 13 and English 13 (steps 38–39, tank-type natural braking and the waist during braking, docs/37–38, F194–F206), one article for both steps. Figures `field38_tank_brake(_en).png` and `field39_tank_waist(_en).png` copied from `figures/` to `images/ambac/`.
- 2026-12-12: Zenn 14 and English 14 (side story 16, docs/39: Ryuki's stance, Kiva's leg raise, All Might's landing boundary, F221–F230) and Zenn 15 and English 15 (pose from a photo / video in the pose-check app, F231–F241). Figures copied to `images/ambac/`; English versions made by `tools/make_en_figures_bangai16.py` (app screenshots: Japanese status bar cut, titles replaced; hero boundary redrawn). The photo/video figures are synthetic (no test photo is used, its terms are unknown).
- 2026-12-23: English 16 and 17 written first (steps 40–48, F249–F272); the Zenn versions come later. 01 and 02 brought up to step 48; 06 now links to 08–12. Figures: `tools/make_en_figures_space.py`. All `$…$` / `$$…$$` formulas were changed to `{% katex %}` tags, the only formula syntax the dev.to [editor guide](https://dev.to/p/editor_guide) describes (not yet checked in a real dev.to preview). The guide also has an optional front-matter field `ai_disclosure_level` (not_disclosed, no_ai, some_ai, fully_autonomous); it is not set yet, the author decides.
