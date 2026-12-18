# UC-AutoMaiL 用サンプルデータ（物理シミュレーション由来）

2026-12-14 作成。詳しい経緯・物理モデル・失敗の記録は [docs/40](../../docs/40_uc_automail_sample_data.md)。

- 生成: `python sims/ucdata/set_a.py` と `python sims/ucdata/set_b.py`（`--rows` で行数、`--seed` で乱数を変えられる。同じ seed なら毎回同じ CSV）
- 答え合わせ: `python sims/ucdata/baselines.py --uc`
- 物理の検算: `python sims/ucdata/check_mujoco.py`（2 リンクアームの numpy 実装が MuJoCo 4.1.0 と 1.6e-11 rad で一致）
- 依存: numpy・pandas（生成）、scikit-learn・UC-AutoMaiL（答え合わせのみ）。MuJoCo は検算だけで使う

**デスクトップ版（GUI）で試すなら [gui/](gui/README.md) の CSV を使ってください**（このフォルダの CSV は Python の API 向けで、GUI では教師あり・時系列が止まります）。

**列名の約束: `true_` で始まる列は「隠れた正解」**。特徴量に入れず、答え合わせだけに使ってください（入れると答えが漏れます）。A2 の正解は別ファイル `ucA2_labels.csv` に分けてあります。

## ファイル一覧

| ファイル | 用途 | 行 × 列 | 1 行の単位 |
|---|---|---|---|
| ucA1_imitation.csv | 教師あり（模倣学習：状態 → 次の行動。回帰と分類） | 1000 × 22 | 1 ステップ（0.05 s）、32 エピソード |
| ucA2_sensor_cycles.csv | 教師なし（潜在表現・異常検知・クラスタリング） | 1000 × 17 | 1 動作サイクル（1.0 s）の要約特徴 |
| ucA2_labels.csv | A2 の正解（状態・異常） | 1000 × 4 | 同上 |
| ucA3_rl_transitions.csv | 強化学習（遷移ログ、オフライン RL 用） | 1033 × 33 | 1 遷移（エピソードを途中で切らないので少し超える） |
| （環境）sims/ucdata/env.py | 強化学習（オンライン用の環境そのもの） | − | gym 互換の `reset` / `step` |
| ucB1_thermal_drift.csv | 時系列① 熱変位（温まるとズレ、冷えると戻る） | 1000 × 16 | 15 s ごと（約 4.2 時間） |
| ucB2_reciprocating_drift.csv | 時系列② 往復でズレが溜まる（バックラッシ・脱調・パルス抜け） | 1000 × 18 | 1 ストローク終点 |
| ucB3_external_sensor.csv | 時系列③ 外部センサーとだけ合わない（たわみ・キャリブ誤差） | 1000 × 22 | 0.1 s ごと（100 s） |
| ucB4_sim2real.csv | 時系列④ Sim2Real（摩擦・慣性の同定誤差） | 1000 × 36 | 0.02 s ごと、5 試行 × 200 行 |

## 共通の物理モデル（セット A・B③・B④）

鉛直面内の 2 リンクアーム（`sims/ucdata/physics.py`）。第 1 リンク 1.2 kg・0.35 m、第 2 リンク 0.8 kg・0.30 m（一様棒）、先端に荷物（点質量）。
運動方程式 M(q) q̈ + C(q, q̇) q̇ + G(q) + 摩擦(q̇) = τ を RK4 で積分。摩擦は粘性＋クーロン（tanh で滑らか化）、トルク上限 8 N·m。
角度 q1 は水平から、q2 は第 1 リンクに対する相対角（肘）。重力は −y。摩擦なしではエネルギーが 5 秒で 7e-7 J しか変わらない（保存則の検算）。

---

## セット A

### A1 教師あり：ucA1_imitation.csv

熟練者（IK で目標関節角を出し、関節 PD ＋ 重力補償）が、ランダムな目標点へ手先を運んで止める。実行した行動にはノイズ（σ = 0.08 N·m）を足し、**ラベルはノイズなしの熟練者の行動**（DART 方式：少しずれた状態からの立て直し方も学べる）。

| 列 | 意味 |
|---|---|
| episode_id, step | エピソード番号と、その中のステップ |
| payload_kg | 先端の荷物の重さ（見えている量として扱う） |
| q1, q2 [rad], dq1, dq2 [rad/s] | 関節角・角速度 |
| ee_x, ee_y [m] | 手先位置 |
| goal_x, goal_y [m] / dx, dy | 目標点 / 目標 − 手先 |
| prev_u1, prev_u2 [N·m] | 1 つ前に実行した行動（履歴の特徴量） |
| **u1_next, u2_next** [N·m] | 回帰の目標：熟練者の次の行動（重力補償に足す残差トルク） |
| **tau1_next, tau2_next** [N·m] | 回帰の目標（別案）：重力補償込みの全トルク |
| **action_class** (0–8) / action_name | 分類の目標：各関節を「− / 0 / +」のどれで押すか（\|u\| < 0.3 N·m は 0）。名前は例 `j1+_j2-` |
| **phase** | 分類の目標（別案）：approach（寄せる）/ brake（止めにいく）/ hold（止まって保持） |

注意: **分割はエピソード単位で**（UC-AutoMaiL なら `group_column="episode_id"`）。行単位で分けると、隣のステップがほぼ同じなので成績が水増しされます。目標列は 7 つあるので、使わない目標列は特徴量から外してください。

### A2 教師なし：ucA2_sensor_cycles.csv ＋ ucA2_labels.csv

アームが 4 種類の往復作業（task_id）を 1000 サイクル繰り返す。制御は名目モデルの逆動力学フィードフォワード＋PD。**機械の状態（regime）は 50〜150 サイクルの塊で続き、制御器はそれを知らない**。1 サイクル（0.7 s の移動＋0.3 s の保持、100 Hz）のセンサー値を要約して 1 行にした。

| 列 | 意味 |
|---|---|
| cycle_id, task_id | サイクル番号、作業の種類（0–3、見えている量） |
| err_rms_q1, err_rms_q2, err_max [rad] | 追従誤差（参照 − エンコーダ）の RMS と最大 |
| final_err_mm | サイクル終わりの手先誤差 |
| settle_time_s | 誤差が 0.02 rad を最後に超えた時刻（0 = 一度も超えない） |
| cur_rms1/2, cur_peak1/2, cur_std1/2 [A] | モータ電流（= トルク / 2.5 N·m/A ＋ノイズ） |
| energy_J | 関節がした仕事の絶対値の和 |
| acc_rms, acc_peak [m/s²] / vel_peak [m/s] | 手先の加速度計、手先速度の最大 |

ucA2_labels.csv（正解）:

| 列 | 値 |
|---|---|
| true_regime | normal 227 / payload 400（申告外の荷物 0.3–0.5 kg）/ worn_friction 143（摩擦 2.5–3.5 倍）/ loose_joint2 230（関節 2 のガタ：トルク不感帯 0.35–0.55 N·m で近似、加速度計に微振動） |
| true_is_anomaly / true_anomaly_type | 36 サイクル（3.6 %）: collision 13（手先に 30 N 級の衝突 50 ms）/ encoder_spike 11（関節 2 のエンコーダが 1 サンプルだけ 0.25 rad 跳ぶ）/ current_stuck 12（電流センサー 1 が途中から固まる） |

### A3 強化学習：ucA3_rl_transitions.csv ＋ 環境 env.py

`ArmReachEnv`（`sims/ucdata/env.py`）：手先を目標へ運び、**止めて保持**できたら成功。gymnasium に依存しないが API は同じ形。

```python
import sys; sys.path.insert(0, "sims/ucdata")
from env import ArmReachEnv
env = ArmReachEnv()                  # discrete=True で 9 通りの離散行動
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step([0.5, -0.2])
```

- 観測（10）: q1, q2, dq1, dq2, ee_x, ee_y, goal_x, goal_y, dx, dy
- 行動: 重力補償に足す残差トルク u（2 次元、±4 N·m）。`gravity_assist=False` で生トルク（難しい版）
- 報酬（0.05 s ごと）: −距離/0.10 − 0.01\|u\|² − 0.2×手先速度 ＋ 保持中 +1。10 ステップ保持で +10・成功。肘が可動域（0.05–2.9 rad）を出たら −10 − 3×残りステップ数で終了。60 ステップで打ち切り

| 列 | 意味 |
|---|---|
| episode_id, policy, step | policy = expert_noisy（熟練者＋手ぶれ σ 0.02/0.05/0.1）/ novice（ゲイン不足・速度の項なし）/ random |
| q1 … dy | 観測（上と同じ 10 個） |
| u1, u2 / action_discrete | 実行した行動 / 9 クラスへ量子化した値 |
| reward | 報酬 |
| next_q1 … next_dy | 次の観測 |
| terminated, truncated, done, outcome | 終了フラグ、結果（success / joint_limit / timeout） |
| return_to_date | そこまでの報酬の和 |
| true_payload_kg | 荷物の重さ（観測には入っていない隠れた量） |

---

## セット B（時系列：測定値と理論値のズレ）

### B1 熱変位：ucB1_thermal_drift.csv

ボールねじの直動軸。軸が一定速度で 300 mm の位置を通る瞬間をレーザー干渉計で測る（理論値 = 300 mm）。2 節点の熱回路（モータ・ねじ）。
**誤差 = ねじの熱膨張（+、11.5e-6/K × 300 mm × ΔT）＋ 追従遅れ（−、グリースの粘度に比例。冷えて硬いほど大きい）＋ ノイズ 0.8 µm**。2 つが逆向きなので、冷えた起動直後は −28 µm、温まると +8 µm まで動く。
運転: 0–10 分 停止 → 10–138 分 運転（冷間起動、ウォームアップなし）→ 138–200 分 休止（冷える、測定なし = NaN）→ 200–215 分 ウォームアップ（30 mm/s）→ 215–250 分 本運転。

| 列 | 意味 |
|---|---|
| time_s, time_min, phase | 時刻、off / run / idle / warmup |
| feed_mm_s | 送り速度（止まっていると 0） |
| cmd_pos_mm / meas_pos_mm / err_um | 理論値 / 測定値（止まっている間は NaN）/ 誤差 [µm] |
| motor_current_A | モータ電流 |
| temp_ambient_C, temp_motor_C, temp_screw_nut_C | 温度センサー（応答遅れ 60 s、ノイズ 0.1 K） |
| true_T_motor_C, true_T_screw_C | 真の温度 |
| true_thermal_um, true_lag_um, true_grease_visc_rel | 熱膨張の分、追従遅れの分、グリース粘度（22 ℃ で 1） |

### B2 往復でズレが溜まる：ucB2_reciprocating_drift.csv

ステッピングモータ（1.8°・16 分割、リード 5 mm → 1 フルステップ 25 µm）で 0 ↔ 100 mm を往復。外部のリニアスケールで実位置を測る。120 ストロークごとに加工条件（速度・加速度・負荷）が変わる。

- バックラッシ: 反転で位置が遅れる。摩耗で 18 → 30 µm に増える
- 脱調: トルクの余裕が足りないほど起きやすい（速度² ・加速度・負荷）。1 回で 4 フルステップ = 100 µm 失う
- パルス抜け: 2 % のストロークで ±1 マイクロステップ（1.6 µm）
- 原点復帰（ホーミング）: 100 ストロークごと、または脱調のあと 30 % の確率で作業者が実施。失った分を 0 に戻す（バックラッシは戻らない）

| 列 | 意味 |
|---|---|
| stroke_id, cycle_id, direction | ストローク番号、往復の番号、+1 / −1 |
| speed_mm_s, accel_mm_s2, load_N | 加工条件 |
| cmd_pos_mm, pulse_cmd_pos_mm | 理論値、開ループのパルス数で数えた位置（指令どおりなので理論値と同じ。これが「内部では合っている」に当たる） |
| abs_enc_pos_mm | モータ軸のアブソリュートエンコーダ（脱調・パルス抜けは見えるが、ねじ側のバックラッシは見えない） |
| meas_pos_mm, err_um | リニアスケールの測定値、誤差 |
| homing, strokes_since_homing | このストロークの前に原点復帰したか、前回からの数 |
| true_backlash_um, true_lost_um_cum, true_stepout, true_pulse_miss, true_p_stepout | 原因の正解（累積の損失、脱調・パルス抜けの発生、そのときの脱調確率） |

### B3 外部センサーとだけ合わない：ucB3_external_sensor.csv

2 リンクアームでピック＆プレース（荷物 0 / 0.5 / 1.0 / 1.5 kg を順に）。**内部エンコーダ（モータ側、17 bit）は正しい**が、実際の手先は ① 減速機のねじれ（トルク / 剛性）② リンクの曲げ（片持ち梁）で下がる。外部カメラには外部パラメータの誤差（ずれ 1.2・−0.8 mm、回転 0.35°、倍率 1.0025）、ノイズ 0.3 mm、欠測 2 %（NaN）がある。レーザー変位計は x = 320–480 mm の範囲でだけ高さ y を 0.02 mm で測る（範囲外は NaN）。準静的（ゆっくり動かす）。

| 列 | 意味 |
|---|---|
| time_s, segment | 時刻、移動の区間番号（40 行 = 4 s ごと） |
| payload_nominal_kg | 公称の荷物の重さ（実物は ±6 % 違う） |
| q1_enc_rad, q2_enc_rad | 内部エンコーダ |
| tau1_meas_Nm, tau2_meas_Nm | 電流から見たトルク |
| x_fk_mm, y_fk_mm | 理論値：エンコーダ角からの順運動学（たわみを知らない） |
| x_cam_mm, y_cam_mm / y_laser_mm | 外部カメラ / レーザー |
| true_x_mm, true_y_mm | 真の手先位置 |
| true_payload_kg, true_joint_twist1/2_mrad, true_link_defl_mm | 原因：実際の荷物、関節のねじれ、リンクのたわみ |
| true_cam_off_x/y_mm, true_cam_rot_deg, true_cam_scale | カメラの校正誤差（定数） |

### B4 Sim2Real：ucB4_sim2real.csv

同じ参照軌道（関節ごとの正弦波、試行ごとに振幅・周期・位相が違う）を、同じ制御器（名目モデルの逆動力学 FF＋PD）で、シミュレータと「実機」で動かした。
シミュレータは同定済みの名目パラメータ。実機の真値は **第 2 リンク質量 +18 %、未申告の先端 0.12 kg、粘性摩擦 ×2.2、クーロン摩擦 ×2.5、ストライベック（低速で摩擦が増える）、トルク応答の遅れ 15 ms**、測定ノイズ。真値は試行ごとに ±6 % ゆらぐ（ドメインランダマイゼーションの幅の答え合わせ用）。

| 列 | 意味 |
|---|---|
| trial, time_s | 試行（0–4）、時刻 |
| q1_ref, q2_ref / tau1_ff, tau2_ff | 参照軌道 / フィードフォワードトルク（名目モデル） |
| q*_sim, dq*_sim, tau*_sim | シミュレータの軌道とトルク |
| q*_real, dq*_real, tau*_cmd_real, cur*_real_A | 実機の測定値、指令トルク、電流 |
| err1_sim_minus_real, err2_sim_minus_real | シミュレータ − 実機 [rad] |
| sim_m2, sim_payload, sim_b1/2, sim_fc1/2 | シミュレータが使ったパラメータ |
| true_m2, true_payload, true_b1/2, true_fc1/2, true_stribeck, true_tau_lag_s | 実機の真のパラメータ（試行ごと） |

---

## 答え合わせの結果（seed 0、1000 行、`baselines.py --uc`）

| データ | 方法 | 結果 |
|---|---|---|
| A1 | UC-AutoMaiL `select_csv`（action_class、エピソード単位の 5 分割） | macro-F1：Random Forest 0.594 ± 0.079、k-NN 0.571 ± 0.120、ロジスティック 0.484 ± 0.024 |
| A1（5000 行に増やす） | 同上 | Random Forest 0.655 ± 0.006、ロジスティック 0.654 ± 0.049 |
| A1 | UC-AutoMaiL `forecast_markov`（phase の遷移） | approach→brake 0.25、brake→hold 0.09、hold→hold 0.96 |
| A2 | UC-AutoMaiL `repeat_clustering_csv`（k = 4） | 正解との ARI：GMM 0.480 ± 0.100、KMeans 0.475 ± 0.091 |
| A2 | Isolation Forest | ROC-AUC 0.938（collision 0.992、encoder_spike 0.890、current_stuck 0.923） |
| A3 | 方策ごとの成績 | expert_noisy 成功 12/12、return −15；novice 0/12、−177；random 0/11、−200 |
| B1 | ねじ温度・送りの線形補正（1 回目の運転で当てはめ、2 回目で評価） | 誤差 RMS 10.2 → 1.0 µm（ノイズの下限 0.8 µm） |
| B2 | アブソリュートエンコーダ → ＋一定のバックラッシ補正 | 93.2 → 12.2 → 2.0 µm（脱調 51 回、原点復帰 19 回） |
| B3 | ズレの大きさ | 順運動学 − 真値 2.57 mm、カメラ − 真値 3.34 mm（RMS） |
| B4 | ズレの大きさ | シミュレータ − 実機 0.018 / 0.045 rad（RMS、関節 1 / 2） |

## 1000 行で違いは見えるか（要点）

- **A2・B1・B2・B3 は 1000 行で十分に見えます**（上の表のとおり、正解との差がはっきり出る）。
- **A1 は「見えるが、ばらつきが大きい」**：1000 行は 32 エピソードしかなく、分割ごとの macro-F1 の標準偏差が ±0.08。5000 行（約 160 エピソード）で ±0.006〜0.05 に縮み、手法の順位も入れ替わった（ロジスティックが 0.48 → 0.65）。手法の比較が目的なら 5000 行以上を勧めます。
- **A3（強化学習）は 1000 行では学習には足りません**（35 エピソード）。ログは方策の比較・オフライン RL の試しまでで、学習させるなら `env.py` を直接回してください（数万〜数十万ステップが目安）。
- **A2 の異常は 36 件しかない**ので、AUC の 95 % 区間は ±0.05 程度の幅があります。異常の種類ごとに比べるなら行数を増やしてください。
- 行数は `--rows` で変えられます（例: `python sims/ucdata/set_a.py --rows 5000`）。セット B は時間軸を `--rows` に合わせて伸ばすので、運転スケジュールの形は保たれます（B1 は 1 行 15 s のまま全体が長くなります）。
