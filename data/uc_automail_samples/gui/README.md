# GUI（デスクトップ版）でそのまま試せる版

上の階層の CSV は Python の API（`select_csv` など）向けで、デスクトップ版では一部が動かない（docs/40 F248）。
ここにあるのは、UC-AutoMaiL 0.4.1a3 のデスクトップ版の仕様に合わせて書き出した版。
生成は `python sims/ucdata/gui_export.py`。
すべて、デスクトップ版と同じ関数（`compare_csv`・`run_series`）で最後まで通ることを確かめた（下の表）。

## GUI の仕様で効いたところ（ソース src/diy_automl/ で確認）

| 学習方法 | 仕様 | 元の CSV で止まった理由 |
|---|---|---|
| 教師あり | 正解列を 1 つ選ぶと、**残りの列すべてが特徴量**。数値のみ・欠損なし。分類のみ（回帰はない）。行ごとの層化 80/20 分割 | A1 に文字列の列（action_name・phase）があった。目標の候補の列（u1_next など）も特徴量に入って答えが漏れる |
| 教師なし | 正解列（任意）以外の列すべてが特徴量。数値のみ・欠損なし・5000 行まで。シルエット係数で選ぶ | 動くが、cycle_id・task_id（番号）まで特徴量に入る |
| 強化学習 | `state, action, next_state, reward` の 4 列の**表形式で決定的な環境**。next_state が state 列にない名前なら終端。Q-learning と SARSA、最大 30 ステップ、割引 0.95 | A3 は連続値の遷移ログで、この形ではない |
| 時系列 | 日時列 1 つと数値列 1 つの**単変量の予測**。日時は厳密に増える等間隔。数値の日時列は名前が `time`・`step` などなら自動で選ばれる。欠損は連続 2 件までしか補完できない | B1 は休止中が欠損（約 250 行続く）、B3 はカメラの欠測、B4 は試行ごとに時刻が 0 に戻る（重複） |

## ファイルと使い方

| ファイル | タブ | 選ぶ列 | 確認した結果（探索の深さ「普通」） |
|---|---|---|---|
| gui_sl_A1_action_class.csv | 教師あり | 正解列 `action_class`（9 クラス） | Random Forest、検証 macro F1 0.585、保留 0.536 |
| gui_sl_A1_phase.csv | 教師あり | 正解列 `phase`（approach / brake / hold） | Random Forest、0.908、保留 0.930 |
| gui_sl_A2_regime.csv | 教師あり | 正解列 `regime`（機械の状態 4 種） | Random Forest、0.994、保留 0.982 |
| gui_ul_A2_sensor.csv | 教師なし | 正解列は「指定しない」 | 階層型（complete）、シルエット 0.744 |
| gui_ul_A2_labels_answer.csv | （答え合わせ用。GUI には入れない） | − | − |
| gui_rl_arm_hold_env.csv | 強化学習 | （4 列を自動で使う） | Q-learning 3.43 ＞ SARSA 2.34（平均割引報酬） |
| gui_ts_B1_thermal.csv | 時系列 | 日時列 `step`（自動）、数値列 `err_um` か `temp_screw_nut_C` | 予測まで完了 |
| gui_ts_B2_reciprocating.csv | 時系列 | `step`、`err_um` | 予測まで完了 |
| gui_ts_B3_external.csv | 時系列 | `step`、`cam_minus_fk_y_mm`（カメラ − 内部モデル） | 予測まで完了 |
| gui_ts_B4_sim2real.csv | 時系列 | `step`、`err2_sim_minus_real` | 予測まで完了 |

## 元のデータとの違い

- A1：特徴量 13 列（荷物・関節角・角速度・手先・目標・1 つ前の行動）＋正解 1 列だけにした。episode_id・step は抜いた。
  GUI は行ごとに分けるので、隣のステップがほぼ同じ行が学習側と評価側に分かれ、**成績は少し甘く出る**（Python 版の `group_column="episode_id"` が正しい測り方）。
- A2：cycle_id・task_id を抜いた。教師なしの答え合わせは `gui_ul_A2_labels_answer.csv` の true_regime と見比べる。
  GUI はシルエット係数が最大のクラスタ数を選ぶので、4 状態ではなく「荷物あり / なし」の 2 つに分かれやすい。
- 強化学習：新しく作った表形式の環境。1 関節の腕（0.35 m・1.2 kg、重力は補償済み）を、角度 21 × 角速度 15 のマスに区切った。
  行動は push_down / coast / push_up（残差トルク −1 / 0 / +1 N·m）。各マスの中心から 0.1 s 動かした行き先のマスが next_state（決定的）。
  目標角 30° の近くで**止まったら** GOAL（+10、終端）、可動域 ±90° を出たら LIMIT（−10、終端）。945 行。theta_deg・omega_rad_s は説明用の列で、GUI は使わない。
- B1：休止中も止めたまま測る（追従遅れなし）ことにして欠損をなくした。温まると伸び、冷えると戻る形はそのまま。
- B3：カメラの欠測をなくした（元の CSV は欠損値処理の練習に使える）。
- B4：1 試行を 1000 行（20 s）にした。
- GUI の時系列は 1 列の予測なので、「温度から熱変位を補正する」「エンコーダとカメラを合わせる」といった**複数の列を使う対策の評価は GUI ではできない**。それは Python の API（上の階層の CSV と `baselines.py`）で。
