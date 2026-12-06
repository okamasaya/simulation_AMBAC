# 再開用メモ

新しい環境でこのプロジェクトを再開するときは、まずこのファイルを読む。

## 現在の状態（2026-12-06：第 2 段階の段階 37・番外編 15 まで）

- 最新の引き継ぎは [docs/handoff/](docs/handoff/README.md)、ノートの全体は棚ごとの索引 [docs/README.md](docs/README.md)（番号の対応表と「今後」もここ）
- 新しい docs / 段階 / 番外編 / F の番号は、main と開いている PR を確かめてから取る（2026-12-06 時点の次：docs 37、段階 38、番外編 16、F194）

## 第 1 段階の終了時の状態

- ブランチ: `claude/lucid-mayer-06omnh`（すべてコミット・push 済み）
- 成果物
  - シミュレーション Sim01〜Sim10（`sims/`）、モデル（`src/ambac/`）、出力（`data/`, `figures/`）
  - ノート（`docs/00`〜`10`、`docs/references.md`）
  - 技術報告書 [87 ページ版](report/AMBAC_technical_report.pdf) と [詳細版 159 ページ](report/AMBAC_technical_report_detailed.pdf)（LaTeX ソースは `report/`）
- ストーリーと目的は [docs/00_purpose.md](docs/00_purpose.md)、全体像は [README.md](README.md)

## 最新の作業（2026-11-23）

- レター論文（`report/letter/`）：原本 `letter.tex` と、学術論文版 `letter_formal.tex`（SF 考証を除いた版）。SF 考証版は別に作成。ブランチ `claude/project-thread-pnh03p`。
- 段階 4 の誤差評価（`sims/field04b_error_budget.py`）と kinematic fit による校正（`sims/field04c_kinfit.py`）。経緯は [docs/13](docs/13_error_evaluation_kinfit.md)。
- **注意**：部品表から組み立てた機体（`assembly.build`）の積分法は implicitfast（1 次）で、角運動量の保存が必要な校正の試験では +1〜2% の系統誤差を生む。校正の試験では RK4 を使う（field04b・04c は XML を置き換えている）。
- 今後、full paper（詳細版）を書くときは、docs/13 の「うまくいかなかったこと」（13.5 節）を必ず含める（ユーザーの方針）。
- full paper（詳細版）は `report/fullpaper/`。tex は版ごとに別ファイル（`AMBAC_fullpaper_v1.tex`, `_v2`, ...）で残し、PDF は `AMBAC_fullpaper.pdf` に上書きする。ビルドは `cd report/fullpaper && latexmk -lualatex -jobname=AMBAC_fullpaper AMBAC_fullpaper_v<N>.tex`。第 1 版（2026-11-26）は 12 ページ。第 4 版（2026-11-27、下半身の段階 18〜24 を第 III 部に追加）は 25 ページ。第 5 版（2026-11-27、段階 25・26 の状態推定を追加）は 26 ページ。第 6 版（段階 27 を追加、失敗の表を 2 つに分割）も 26 ページ。第 7 版（段階 28・29：しきい値 6 cm と MPC、F55〜F58）は 27 ページ。第 8 版（2026-11-28、第 IV 部にトリプルアクセルの節 sec:axel、F63〜F85、tab:fail5・fail6）は 31 ページ。第 9 版（2026-11-28、sec:axel を「慣性モーメント → 論文 → 頭上と胸の前の比較（シミュレーション＋UC-AutoMaiL）」の流れに組み替え、番外編 08 と F86〜F89、tab:fail7・tab:axelarm・tab:axelphase）は 34 ページ（目次つき）。第 10 版（2026-11-30、段階 31〜35・番外編 09・10 と、横断の結論「止める」の節 sec:stop、F90〜F128 の tab:fail8〜fail10）は 45 ページ。表が増えて段組をまたぐ表（tab:stages）が上に収まらず、以降の表がすべて末尾に溜まったので、浮動体の割合（\topfraction・\dbltopfraction など）を広げた。ビルド後は、表が本文の近くにあるか（末尾に溜まっていないか）も確かめる。概要は 1 ページ目にぎりぎりなので、足すと Overfull \vbox が出る（第 8 版で概要を削って直した）。ビルド後は log の Overfull と、表が下にはみ出していないかを確認する。
- 画面のないクラウドでは `MUJOCO_GL=disable` で実行する（osmesa が入っていない場合）。
- 番外編（アルミ棒 + iPhone 2 台、2026-11-26）：解析 `sims/bangai01_bar_imu.py`（予測・phyphox の CSV の読み込み・2 台の時刻合わせ・振り子の当てはめと逐次更新・回転の当てはめ・誤差評価・合成データ・toy MC・MuJoCo の確認）。使い方は `data/bangai01/README.md`、経緯と失敗（F14〜F19）は docs/13 の 13.5・13.7 節。実測はまだ（棒は未購入）。

- 下半身の本格的な検証（2026-11-27〜）：計画と記録は [docs/14](docs/14_lower_body.md)。段階 18（`sims/field18_legcone.py`、約 2 分）で宇宙の脚の円錐を MuJoCo で照合。失敗は F21〜F24。段階 19（`sims/field19_ankle.py`、約 3 分＋誤差の評価 `errors` 約 10 分）で足裏の摩擦と足首。失敗は F25〜F29。段階 20（`sims/field20_biped_steps.py`、約 8 分＋`errors` 約 25 分）で二本脚の段差。失敗は F30〜F35。段階 21（`sims/field21_walk.py`、`main` 約 4 分＋`errors` 約 6 分＋`landscape` 約 4 分＋`figure`）で 3 次元の二本脚の歩行。失敗は F36〜F38。段階 22（`sims/field22_armswing.py`、`main` 約 3 分＋`errors` 約 6 分＋`figure`）で歩くときの腕の振り。失敗は F39〜F40。段階 23（`sims/field23_stabilizer.py`、`main` 約 4 分＋`errors` 約 20 分＋`push`・`noise` 各 1〜2 分＋`figure`）で歩行の閉ループの安定化。失敗は F41〜F42。段階 24（`sims/field24_stepping.py`、`main` 約 13 分＋`errors` 約 28 分＋`from_state` 約 5 分＋`figure` 約 4 分。計画し直しが重い）で押されたら足を踏み出す。失敗は F43〜F45。段階 25（`sims/field25_estimation.py`、`main` 約 9 分＋`figure`）で重心の状態推定（推定器は `field21_walk.Estimator`）。失敗は F46〜F49。段階 26（`sims/field26_odometry.py`、`main` 約 10 分＋`figure`）で脚のオドメトリ（`Estimator` の `anchor: "odo"`）。失敗は F50〜F52。段階 27（`sims/field27_push_estimated.py`、`main` 約 1 時間 50 分＋`figure`）で推定した重心での踏み出しと逆向きの禁止（`no_rev`）。失敗は F53〜F54。次は踏み出しのしきい値の決め直し・足の置き場所の MPC（計画の作り直しを軽くするのが先）・立っている足の滑りの検出。段階 28（`sims/field28_threshold.py` は図だけ。計算は `field27_push_estimated.py threshold` 約 20 分）で踏み出しのしきい値を 6 cm に決め直し、推定した重心でも前後 50 N·s。計画し直しを速くする `stab` の `fast`（既定 off）。失敗は F55。段階 29（`sims/field29_mpc.py`、`main` 約 3 分＋`figure`。osqp が要る）で、計画を前もって作らず実行中に解く足の置き場所の MPC。失敗は F56〜F58。次はサーボの遅れを入れた MPC・推定した重心での MPC・立っている足の滑りの検出・full paper v7。段階 30（`sims/field30_uc_automail.py`、`main` 約 6 分＋`timing`＋`figure`）で、自作パッケージ UC-AutoMaiL（TestPyPI 0.4.0a9）の EKF / UKF を重心の推定に差し替え（線形では手書きの KF と一致）。番外編 02（`sims/bangai02_uc_ukf.py`、約 1 分）で振り子の周期を UKF / EKF で推定。入れ方とパッケージへのフィードバックは [docs/15](docs/15_uc_automail_trial.md)（0.4.1a0 で再確認：入れ方・`__all__` が直り、`filter_diagnostics` / `evaluate_filter_consistency` が加わった。フィルタの本体は同じ）。失敗は F59〜F62。段階 31（`sims/field31_mpc_delay.py`、docs/24）でサーボの遅れを見込んだ MPC。失敗は F95〜F100。段階 32（`sims/field32_foot.py`、`tune` 約 8 分＋`test` 約 27 分＋`sense` 約 10 分＋`sys` 約 23 分＋`posthoc` 約 27 分＋`figure`、docs/25）で真骨彫風の足首（2 段の足首・ひねり）と足指（`field21_walk` の `extra["foot"]`、つま先離れは `execute_mpc(toe_off=)`）。失敗は F101〜F105。段階 33（`sims/field33_squat.py`、`tune` 約 10 分＋`depth` 約 11 分＋`test` 約 19 分＋`sys` 約 12 分＋`figure`、docs/26）でスクワット（かかとを着ける・上体を倒す・かかとを上げて足指で支える）。失敗は F106〜F110。段階 34（`sims/field34_double_knee.py`、`depth` 約 6 分＋`test` 約 25 分＋`sys` 約 11 分＋`errata` 約 12 分＋`posthoc` 約 32 分＋`figure`、docs/27）で二重関節の膝（`field21_walk` の `extra["knee"]`、腿とふくらはぎの肉の当たり）。段階 33 の A の重力の補償の並びを直した（F111）。失敗は F111〜F114。段階 35（`sims/field35_poses.py`、`depth` 約 8 分＋`pose` 約 16 分＋`drop`・`sys` 各 1 分＋`figure`、docs/28）でクウガ（片足のつま先の着地）と龍騎（広く構えた深いしゃがみ）のポーズ、膝の靭帯（曲がり過ぎのストッパー。`execute_squat(lig=)`）、落下の着地。失敗は F115〜F121。 番外編 10（`sims/bangai10_trinity.py`、`main` 約 1 分＋`errors` 約 7 分 × 2＋`sys` 約 2 分＋`posthoc`＋`summary`＋`figure`、docs/29）でアギト トリニティフォームの 2 本の武器（写真から寸法を推定）を両手で振る負荷・反動・AMBAC での打ち消し。失敗は F122〜F128。 番外編 11（`sims/bangai11_fiction.py`、`check`・`air`・`lap` 各 10 秒前後＋`errors` 約 16 分＋`sys` 約 1 分＋`comp` 約 1 分＋`figure`、docs/30）でフィクションの慣性の制御：νアスラーダ AKF-0 のリフティングターン（公式の諸元。空中の向き変えのファン・車輪のジャイロ・着地のスピン・区間の時間）。失敗は F129〜F133。D-LIVE!!（10 巻 episode31）の、並走する 2 本のモノレールの間に CRJ200 を受け止めて止める場面は `sims/bangai11_dlive.py`（`run` 約 1 秒＋`errors` 約 10 分＋`sys`＋`figure`、docs/30 の 30.12〜）。失敗は F134〜F136。作中の条件を全部入れる場合（翼が屋根に触れたら起爆・フラップ・横の傾き）は同じスクリプトの `story`・`story_check`・`story_errors`（約 25 分）・`cars`（約 10 分）・`story_figure`（docs/30 の 30.21〜）。失敗は F137〜F138。原作の条件と事後の解析（フラップの角度・止める力の見積もり違い：`post5_flap` 約 1 分・`post5_brake`・`post5_figure`、30.37〜）。原作の条件（10 巻で確認：2 編成 12 両・100 km/h・相対 50 km/h・向かい風 8 m/s・10° の進入）は `canon`・`canon_check`・`canon_errors`（約 3 秒）・`canon_sys`・`canon_dv`（事後、約 30 秒）・`canon_figure`（docs/30 の 30.29〜）。失敗は F139〜F141。 段階 36（`sims/field36_beyond.py`、`table`・`stop` 各数秒＋`impact` 約 15 分＋`drop2` 約 3 分＋`drop1` 約 1 分＋`fast` 約 5 分＋`sys` 約 2 分＋`summary`・`figure`（`sims/field36_summary.py`）、docs/31）で限界を超えた動き：関節 1 つの台で余力の式とストッパーの形（硬い端・ばね・靭帯の形・逃がし）、体全体で両足・片足の着地と速いしゃがみを限界の先まで。`execute_squat(probe=True)` で範囲の端の力・上体の G を記録。失敗は F142〜F148。 番外編 12（`sims/bangai12_hammer.py`、`flight` 約 1 分＋`need`・`check`＋`main` 約 2 分（4 並列）＋`speed`・`upgrade`・`errors`・`sys`・`posthoc` 各 1 分前後＋`summary`・`figure`、docs/32）で、ロボットがハンマー投げで 85 m を超えるには：85 m に要る速さ 29.3 m/s、回転台のロボット（腰のヨーが無限に回る、脚は世界に固定して床に要る力を測る）で、逆回りを硬く決めると全部倒れ、やわらかく任せると立てる（余裕は CoP の 1〜2 割）。失敗は F149〜F162。 番外編 13（`sims/bangai13_transam.py`、`scale`・`table`・`gravity` 各数秒＋`body`・`body_kpfix` 各約 2 分＋`summary`・`figure`、docs/33）でトランザム（ガンダムエクシア）の「3 倍」を、段階 36 の余力の式と体全体で。失敗は F163〜F164（番外編 12 のハンマー投げが F149〜F162）。 番外編 14（`sims/bangai14_vmax.py`、`check` 約 1 分＋`main` 約 7 分＋`main full`（事後、約 8 分）＋`judge`・`figure`、docs/34）でレイズナーの V-MAX を無重力の抱え込み（AMBAC）と予定外の止まれで。失敗は F165〜F168。 番外編 15（`sims/bangai15_hero_landing.py`、`check`・`human`・`comp`・`sys`・`ironman`・`thrust`・`allmight`・`deadpool` 各数秒〜約 30 秒（4 並列）＋`summary`・`figure`、docs/35）でヒーロー着地（膝と拳の 3 点）を両足・前転と比べ、アイアンマン（スーツの重さ・推力と遅れ）、オールマイト（二乗三乗・筋力・やわらかい床）、デッドプール（犠牲のパッド）。2 次元の人の体（揺れる質量つき）、骨の負荷 = 関節の反力 + 筋の力。失敗は F169〜F180。次は F181。

## 環境の準備

デスクトップで準備する場合（シミュレーション場など画面が必要な作業）は [docs/LOCAL_SETUP.md](docs/LOCAL_SETUP.md) を参照。以下はクラウド（Linux）向け。

### Python（シミュレーション）

```bash
pip install -r requirements.txt
```

### LaTeX（報告書の組版、Ubuntu の場合）

```bash
apt-get update
```

```bash
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends texlive-luatex texlive-lang-japanese texlive-latex-recommended texlive-latex-extra texlive-pictures texlive-science latexmk fonts-noto-cjk
```

## 動作確認（数分）

```bash
cd sims && python sim01_single_arm.py && python sim02_cyclic_gait.py
```

```bash
cd report && latexmk -lualatex main.tex && latexmk -lualatex main_detailed.tex
```

Sim01 で「腕振り 180° での最大姿勢変化: -16.04°」、報告書が 87 ページ・159 ページになれば正常。

## 実行の順序と依存関係

- `sim03_rw_vs_ambac.py` は `data/sim03_optimal_loop.json` を保存し、Sim04・Sim05 がそれを読む。
- `sim05b_allocation.py` は学習済み方策 `data/sim05b_policy.npy` を再利用する（再学習は `RETRAIN=1`、約 12 分）。
- `sims/detail_figures.py` は詳細版の追加図（`figures/detail/`）と `data/detail_summary.txt` を作る。
- 参考文献を変えたら `python tools/references.py`、表を作り直すなら `python tools/report_tables.py` を実行してから報告書を組む。

## 次の作業の候補（第 2 段階）

詳細は `docs/00_purpose.md` の「第 2 段階」と、詳細版の「第 2 段階の詳細計画」の章を参照。

1. 部品の組み合わせ（アセンブル）を入力に、第 1 段階の評価をまとめて実行して性能表を出す仕組み
2. 校正値の定義と、AMBAC ループの周回中の姿勢の波形を使った慣性パラメータの自己同定（詳細版の D14 で実現性を確認済み）
3. アクチュエータ（油圧・電動）の簡易モデル
4. 人の動き（モーションキャプチャー）のデータとの接続（ひねりの扱いに注意）
5. 動的な動作（踏み出し、勢いを使った段差の乗り越え）

## シミュレーション場の検討（途中経過）

第 1 段階の振り返りの中で、PC 上に「試験場」（何もない地球の重力下の空間）と「ステージ」（障害物などを置ける空間）を用意し、
アームだけのモデルや実際に作ろうとしているモデルを動かして、物理モデルやキャリブレーションデータを作る構想が生まれた（格闘ゲームの練習モードと各ステージのイメージ）。
実現方法の検討記録と案は [docs/11_simulation_field_plan.md](docs/11_simulation_field_plan.md)。要点は次のとおり。

- 物理の検証は MuJoCo（CPU で軽い、Python、Windows 可）、見た目と人の動きは Blender を本命とする（ゲームエンジンは後で再検討）。
- 第 1 段階の基準値（Sim01 の −16.04°、Sim02 の +2.98° など）との照合で、シミュレータの妥当性を判断する（3 層の照合）。
- 実機の代わりに「答えを隠した仮想の実機」を使い、キャリブレーションの手順と精度を PC 上で確かめる。
- DIY_AutoML とは CSV・JSON で疎結合につなぐ。
- 実装の進み具合（docs/11 の 11.10）：段階 1（宇宙の試験場、Sim01・02 と照合）、段階 2（地上、Sim06 と照合）、
  段階 3（部品表からの組み立て）、段階 4（仮想の実機によるキャリブレーション）、段階 5（性能表・校正データ・Excel の書き出し）、
  段階 6（腰の戦略の最適化）、段階 7（モーターの定格）、段階 8（段差・坂の走行、試作）、段階 9（二本脚と戦車型の比較）、段階 10（板をつないだ履帯の正確なモデル）、段階 11（左右 2 本の履帯と旋回）、段階 12（腕の振りと履帯による向きの制御）、段階 13（腕の反作用への対策の段階的な比較）、段階 14（トルク制御の肩と流体ブレーキ）、段階 15（機能を分けた組み合わせ）、段階 16（繰り返しの発熱・放熱と MR の劣化）、段階 17（3 軸の肩＋肘の腕全体への適用）まで完了。第 2 段階のまとめは docs/12_stage2_summary.md。主な場面の GIF は figures/field/gifs/（sims/field_gifs.py）。
- 実行：`pip install -r requirements-field.txt`、`cd sims && MUJOCO_GL=osmesa python field01_space.py`（field02〜17 も同様。field09 は field06 の結果を読むので、06 → 09 の順に実行）。
- 次の一歩：第 2 段階の報告書（LaTeX）、関節ごとの部品の重さを含めた設計、腕組み（肩甲骨を含む）の動作、速く振ったときの横の転倒、二本脚の段差の試験、起動輪の歯・グローサー、腰の戦略とモーターの定格の同時検討、二本脚の段差の試験、DIY_AutoML での推定（docs/11 の「段階 12 以降の候補」。DIY_AutoML はユーザー側で開発中のため後回し）。

## 今後のアイデア（着想のメモ）

第 1 段階の終わりに、対話の中で出てきた着想。第 2 段階以降の問いの候補として残す。

### 1. フィギュアの関節設計の進化を「要件の手本」にする
- 最新のアクションフィギュア（バンダイのフィギュアーツなど）やガンプラは、肩を内側に寄せる・前に出す機構を積極的に取り入れている（ユーザーの知見）。
- これは Sim08 の「腕組みには肩甲骨の前方突出に当たる機構が必要」という結果と同じ結論。作り手が実物で試行錯誤してたどり着いた答えと、シミュレーションの答えが一致した。
- 新作での改善点（どの関節が追加・変更されたか）を、人間らしい動きに必要な自由度の「経験的な要件リスト」として集め、シミュレーションで裏付ける、という進め方ができる。

### 2. 動きの起点は「腰」ではなく「股関節」
- アニメーターは、腰ではなく股関節の動かし方を意識して作画している（ユーザーが聞いた話）。
- Sim09・Sim10 の「腰の戦略」は、実際には股関節を軸にした上体の回転としてモデル化しており、英語の hip strategy も股関節を指す。
- 用語は「股関節の戦略」に寄せるのが正確かもしれない。全身モデルでは、動きの起点として股関節の自由度と上体の質量を重視する。

### 3. 今のロボットで複雑な動作をさせるには何が必要か
第 1 段階の結果から整理した仮説：
1. 必要な場所に自由度を置く（3 自由度の肩＋肩甲骨、股関節まわりで動かせる重い上体）。数より場所。
2. 全身で運動量を扱う（腕の反作用を上体で打ち消すなど）。
3. 物理の構造（動きの「型」）を制御・学習に組み込む。
4. 動作を「順序」として計画する（3 次元の回転は非可換）。
5. 校正値でシミュレーションと実機の差を埋める。

### 4. AI が教師なしで「AMBAC ではない」制御手段を見つける可能性
- Sim05 Part C では、学習方策も最適制御も AMBAC をほとんど使わず、スラスタと外乱を利用する解に落ち着いた。
- Sim06 では、摩擦の非対称性（速く振ってゆっくり戻す）で台車が回る、AMBAC とは別の仕組みが現れた。
- 物理の知識なしで探索させ、見つかった解を「ループ型」「摩擦型」「外乱利用型」などに、曲率マップや角運動量の収支で分類・説明する枠組みを作る。
- 定跡の常識から出てこない手が構造の観察から生まれた例として、将棋の藤井システム（居飛車穴熊に対して、居玉のまま急戦で攻める）のたとえが対話の中で出た。正面から設計した最適円ループより、学習が見つけた可動域いっぱいのループが強かったことも同じ構図。

### 5. スペースコロニーの自転機構への展開（第 3 段階の候補）
- 遠心力で重力を生む自転コロニーは、それ自体が巨大なリアクションホイール（大きな角運動量、ジャイロのような振る舞い、向きを変えると歳差運動）。
- 内部の人・水・物資の移動で回転軸がぶれるので、内部の質量を能動的に動かしてバランスを取る必要がある。文字どおりの Active Mass Balance。
- 本プロジェクトの枠組み（$L = A\omega + B\dot q$、角運動量の容量、接続と曲率）を、回転座標系（コリオリ力・歳差運動を含む）に拡張して検証できる。

### 6. マグネットコーティングとムーバブルフレーム（第 2 段階の結論との対応）
第 2 段階の最後の対話で出た着想（ユーザーの指摘）。作品の中の技術の進化が、シミュレーション場の結論と同じ順番をたどっている。
- **マグネットコーティング**（パイロットの反応に機体の関節が追いつかなくなり、磁気で関節の動きを良くする）
  ↔ 段階 13：関節の応答の遅れ（サーボの遅れ）が急ブレーキを生み、車体を乱す。段階 14〜17：磁場で粘りを変える MR 流体で「止める・保持する」を制御する。
- **ムーバブルフレーム**（内部の骨格と装甲を分け、骨格が動きを受け持つ）
  ↔ 段階 15・17：動かす・止める・保持するを別の部品に分ける（機能の分担）。部品を組み替える AC のアセンブルとも相性がよい。
- 機体を速くすると、次に問題になるのは「止め方」と「関節の性質」。第 42 話の AMBAC から始めた問いが、作品の技術の進化と同じところに着地した。

### 7. アギトのトリニティフォーム：長さの違う 2 本の武器（ToDo、2026-11-29 ユーザー）
- ストームハルバード（長い）とフレイムセイバー（短い）を両手に持つと、左右の腕の慣性が非対称になる。左右の腕の振りで角運動量を打ち消す（段階 22 の腕の振り）とき、非対称な慣性をどう配分するかは AMBAC のヒントになる。
- 腕の振り・武器の研究なので、下半身の段階（段階 33 スクワット〜）が一段落してから。腕を作り直すとき（docs/25 の 25.1、肩 3 軸＋肘＋前腕の回旋＋手首 2 軸）に合わせて扱う。

## 作業上の注意

- 報告書の正本は `report/`（`docs/` の Markdown を更新しても報告書には自動で反映されない）。
- 作品由来の情報（第 42 話の台詞、ガンダムセンチュリー、大西さんの記事）は、ユーザー提供の情報に基づく。記事名など未照合の点は参考文献に注記している。
- 修正の記録は報告書の付録「数値計算の方法と検証」にある（Sim06 の関節制約の不具合など）。

- 番外編 03（2026-11-27）：トリプルアクセルを腕を伸ばしたまま跳べるか（体格・技術・運動能力の切り分け）。`sims/bangai03_axel_arms.py`（`poses`・`flight`・`factors`・`errors` 約 3 分・`anneal` 約 6 分・`figure`）、体のパラメータは `configs/body/`（de Leva 1996 の男女、ノギスで測った人形用の `bodychan_template.json`）。腕の動きを与え、胴体は運動量と角運動量の保存から解く（位置サーボは発散した、F63）。UC-AutoMaiL 0.4.1a0 の `annealing.search_subsets` を使う。記録は [docs/16](docs/16_axel_arms.md)、失敗は F63〜F70（F59〜F62 は PR #29 の docs/15）。
- 番外編 04（2026-11-27）：肩の可動域と筋力の上限を入れたブラインド解析。`sims/bangai04_shoulder_blind.py`（`run COND SEED` 1 本 18〜65 分、`metrics`、`comp`、`figure`）。事前登録は docs/17 の 17.1〜17.4（最適化の前にコミット）、変更は 17.5。判定は「弱い支持」（上限ありの方が滑らか、LDLJ 5.2σ・SPARC 1.3σ）。文献の筋力では接触なしで 3A に届かない（最良 1.99 回転、F72）。失敗は F71〜F75。
- 番外編 05（2026-11-28）：羽生結弦（2021, 人間科学研究 補遺号 1–7）の論文との突き合わせ。`sims/bangai05_sensor_check.py`（`main`、`mc`、`figure`）、docs/18。論文に数値の結果がない（F76）ので、Perception Neuron 2.0 の仕様（±2000 °/s、±16 g、60 Hz）で比べた。普通の 3A の胴体の最大 ω は 2005 ± 172 °/s（上限の境目）で「回転は追えた」と一致、頭上の 3A なら 0.54 回転数え落とす。失敗は F76〜F78。
- 番外編 06（2026-11-28）：論文の所見と矛盾しないパラメータの総当たり。`sims/bangai06_param_scan.py`（`check`、`scan` 約 80 秒、`lit`、`figure`）、docs/19（19.1〜19.2 は事前登録）。体格と L は L/I でしか決まらない、「追えた」は主に滞空 ≳ 0.67 s を示す、腕の形は弱くしか区別できない（文献の L で胸で組む形が約 3 倍、C2 だけでは 1.3 倍）。失敗は F79〜F81（F79 は番外編 05 の言いすぎの訂正）。生データが来たら C2 を実測の頭打ちの時間に置き換えて再実行。
- 番外編 07（2026-11-28）：踏み切りの外乱を腕の制御で打ち消せるか（桑田投手・武豊騎手のたとえ）。`sims/bangai07_robust.py`（`check`、`run main|strong`、`summary`、`figure`、各 約 3.5 分）、docs/20（20.1〜20.4 は事前登録）。最後の微調整（S1）は開く時刻のばらつきを 2 倍にして回転数のばらつきを半分にする（r = −0.89、桑田の型を再現）。腕で回転は増やしにくい。片腕で軸の傾きを平均 3° 直せるが 8° 超は無理。失敗は F83〜F85。
- 番外編 03〜07 のまとめ（2026-11-28）：docs/21_axel_summary.md（結論「止める・保つ制御の質」、5 つの検証の表、数値と誤差、事前登録の手順、F63〜F85 の分類、地上の腕・下半身 MPC とのつながり、次の候補）。full paper 第 8 版に第 sec:axel 節として反映。
- 番外編 08（2026-11-28）：番外編 04 を体との接触（押すだけ、μ 0.5）と手を組む力（≤ 220 N）を入れてやり直し。`sims/bangai08_contact_blind.py`（`run COND SEED` 1 本 58〜110 分、`metrics`、`phase`、`figure`）、docs/22（22.1〜22.4 は事前登録）。H1（3A に届く）は支持しない（最大 2.01 回転）。最適化は接触を一度も使わなかった（F89）。診断：手を組めば頭上で保つのは筋力の範囲（余裕 35 N·m）、回転中に動かす・開くのは 130〜200 N·m 足りない。F86（番外編 04 の上限なしの解は手が重なっていた）〜F89。長い計算は環境が見張る形（背景の実行、2 時間の上限）で回し、途中経過を保存する。
- 番外編 09（2026-11-28）：感覚の誤差（ばらつき k・偏り b）と遅れ D を入れて、腕を開く時刻を決める判断の時刻 t_c を探す。肩の制約は「いつもの 3A の最大のトルクを超えない」（開く ≥ 0.10 s、片腕 a ≤ 0.5）。`sims/bangai09_sense_delay.py`（`check`、`run A_strong|A_seed12|A_main` 各 8〜9 分、`run B_k1` 約 25 分、`summary`、`posthoc`、`figure`）、docs/23（23.1〜23.4 は事前登録）。H1・H3 支持、H2・H4・H5 支持しない。遅れは最良の成功率をほとんど下げず、良い時刻の窓を狭める（k = 1 で 250 → 50 ms）。感覚の質は遅れの 5 倍以上効く。偏り 3 % で得が半分。肩の制約と感覚の誤差で片腕の傾き直しの得は +4.5 pt。F90〜F94。
