# ROS 2 でシミュレーターを動かす（Windows 11、WSL なし）

ROS 2 Jazzy を Pixi（パッケージ管理ツール）と RoboStack（conda 形式の ROS 2 の配布）で Windows に直接入れる。管理者権限・再起動・Linux・Visual Studio は不要。
MuJoCo の計算は `ros2_ws/src/ambac_sim` のノードが行い、RViz2 に表示する。

> 状況（2026-12-18）：この PC（Intel UHD 730、メモリ 16 GB）で、導入・ビルド・トピックとサービスの通信・RViz2 の表示を確認済み。

## 1. 入れる

Pixi がなければ先に入れ（`winget install prefix-dev.pixi`、またはこの PC のように `~\.pixi\bin\pixi.exe` に置く）、`ros2_ws` で実行する。約 4.4 GB を `ros2_ws\.pixi` に使う。

```powershell
cd ros2_ws   # リポジトリの直下から
$env:Path = "$HOME\.pixi\bin;$env:Path"
pixi install
pixi run colcon build --base-paths src
```

ノードの Python を変えたら、`pixi run colcon build --base-paths src` をやり直す。

## 2. 動かす

以下はすべて PowerShell で、`ros2_ws` から実行する（新しいターミナルでは上の `cd` と `$env:Path` を先に行う）。Git Bash は `/ambac_sim/reset` のような名前をファイルのパスに変えてしまうので使わない。

```powershell
pixi run ros2 launch ambac_sim sim.launch.py
```

RViz2 で、宇宙の機体が腕と脚のループ（Sim02）を繰り返し、胴体が 1 周（4 秒）で約 3° ずつ回れば正常。止めるときは Ctrl+C。

別のターミナルから、通信の試験（指令を送るのでループは止まる）と、ループの再開：

```powershell
pixi run python src/ambac_sim/test/check_ros.py
pixi run ros2 service call /ambac_sim/reset std_srvs/srv/Trigger
```

全部の機体を 1 つの画面で順番に動かす（RViz2 を閉じると終わる。名前を並べると、その機体だけ）：

```powershell
pixi run ros2 run ambac_sim show_all
pixi run ros2 run ambac_sim show_all tracked_arm twin_track_arm
```

見本の動きから指令への切り替えの試験（ノードは自分で起動して終わらせる）：

```powershell
pixi run python src/ambac_sim/test/check_switch.py
```

履帯の機体だけを動かす：

```powershell
pixi run ros2 launch ambac_sim sim.launch.py robot:=tracked_arm stage:=practice
```

どの機体も、起動すると見本の動き（`ambac_sim/motions.py`）を繰り返す。`/joint_command` か `/cmd_vel` を受けると見本を止めて指令に従う。最初から止めておくには `demo:=false` を付ける。RViz2 を閉じるとノードも終わる。

## 3. 段差と坂

板をつないだ履帯は実時間で計算できないので、先に計算して記録し、RViz2 で実時間の速さで再生する。

```powershell
pixi run python tools/terrain_scan.py check
pixi run python tools/terrain_scan.py run
pixi run python tools/terrain_scan.py fine
pixi run python tools/terrain_scan.py report
```

`check` は段階 10 の結果との照合、`run` は段差 0.05〜0.25 m と坂 10〜31°（162 回）、`fine` は段差の境目（162 回）、`report` は表（`data/ros2_terrain_summary.txt`・`data/ros2_terrain.json`）。途中で止めても続きから再開する。記録は `ros2_ws/recordings/`（git には入れない）。

```powershell
pixi run ros2 run ambac_sim replay recordings/twin_track_arm_step_0.175_active.npz recordings/twin_track_arm_slope_28_down.npz
```

RViz2 を閉じるまで繰り返す（`--once` で 1 回だけ）。題名は、成功なら緑、失敗なら赤になる。

### 結果（2026-12-18、周速 0.15 m/s、μ = 0.6、荷物 10 kg）

> **注意（同日の訂正）**：腕と荷物は、モデルでは段・床・車体と接触しない設定になっている。記録を調べると、「下ろす」と「能動」では荷物が段に約 9〜13 cm めり込んでいた。この 2 つの姿勢の段差の数字は、実際には不可能な動きを含む。すり抜けがないのは「前に伸ばす」だけ。

段差の境目。段の位置を 3 通りに変えて、3 回とも越えられた最大の高さ（15.5 cm から 5 mm 刻みで途切れなく）：

| 腕の姿勢 | `linked_track_arm` | `twin_track_arm` |
|---|---|---|
| 前に下ろす | 16 cm | 15.5 cm |
| 前に伸ばす | 17 cm | 17 cm |
| 能動（機首が上がるほど前へ伸ばす） | 18.5 cm | 18 cm（18.5 cm は 2/3、19 cm は 3/3） |

- 腕を後ろにたたむと、どちらも 10 cm まで（2.5 cm 刻み、各 1 回）。12.5 cm で後ろに転倒する。
- `tracked_arm`（転輪の列の近似）は、下ろす・能動で 15 cm、伸ばすで 12.5 cm、後ろで 10 cm（2.5 cm 刻み、各 1 回）。段の角で止まりやすく、近似の限界が入る（docs/11 の段階 8）。
- 坂は、3 機体とも腕の姿勢によらず 28° まで成功、31° で失敗。摩擦の限界 atan(0.6) = 31.0° と合う。
- 段階 8・10 も、同じ姿勢と同じ接触の設定を使っている。調べると段に最大 10 cm、車体に最大 12 cm めり込んでおり、長い履帯の 0.30 m は 0.29 m に訂正した（docs/11 の段階 10、`sims/field10_arm_clearance.py`）。


### 腕の動かし方の最適化

腕と荷物が、床・段・自分の車体から 2 cm 以上離れることを条件に、腕の規則（機首の角度と角速度だけから、上腕と前腕の角度を決める。9 変数）を CMA-ES で最適化した（`tools/optimize_arm.py`）。

```powershell
pixi run python tools/optimize_arm.py train linked_track_arm
pixi run python tools/optimize_arm.py verify linked_track_arm
pixi run python tools/optimize_arm.py record linked_track_arm 0.18 0.24
pixi run ros2 run ambac_sim replay recordings/arm_linked_track_arm_24cm_forward.npz recordings/arm_linked_track_arm_24cm_opt.npz
```

`linked_track_arm` の検証（学習に使っていない段の位置 5 通り。途中で腕が当たった走行は失敗に数える）：

| 腕の使い方 | 5 回とも越えた高さ | その先 |
|---|---|---|
| 前に伸ばしたまま | 17 cm | 17.5 cm は 4/5、18 cm 以上は 0/5 |
| 手作り（水平に近づけ、車体に当たる手前で止める） | 18 cm | 18.5 cm は 1/5、19.5 cm 以上は 0/5 |
| 最適化 | 24 cm（20 cm だけ 4/5） | 25・26 cm は 4/5、27 cm は 0/5 |

- 越え方：機首が 30° を超えて上がると、腕を前下へ振って機首を押し戻す。
- モーターのトルクは、上限なしだと最大約 1100 N·m。300 N·m に制限しても 18・20・22・24 cm は各 3/3。200 N·m では 20 cm まで。
- 弱いところ：摩擦 0.5 では、17 cm が 0/3、20 cm が 1/3（23 cm は 3/3）。荷物 5 kg では 23 cm が 0/3。条件が変わると、低い段のほうで失敗することもある。

`twin_track_arm` は、`linked_track_arm` の規則から始めて 18 世代学習した。検証の条件は同じ：

| 腕の使い方 | 5 回とも越えた高さ | その先 |
|---|---|---|
| 前に伸ばしたまま | 17 cm | 17.5 cm は 2/5、18 cm 以上は 0/5 |
| 手作り | 17.5 cm | 18・18.5 cm は 3/5、19 cm 以上は 0/5 |
| 最適化 | 26 cm（23 cm だけ 4/5） | 27 cm は 0/5 |

- 摩擦 0.5 では、17・20 cm が 3/3、23 cm が 2/3。荷物 5 kg では、20 cm まで 3/3、23 cm は 0/3。
- 試した高さは 1 cm 刻み（伸ばしたままと手作りは 5 mm 刻み）。5 回の試行なので、成功率の細かい違いは読み取れない。
- **上の 26 cm は、モーターのトルクに上限がないときの値**（標準の条件で最大約 1340 N·m）。上限をつけると下がる（各高さ 3 回）：

| トルクの上限 | 18 cm | 20 cm | 22 cm | 24 cm | 26 cm |
|---|---|---|---|---|---|
| 200 N·m | 3/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| 300 N·m | 3/3 | 3/3 | 3/3 | 0/3 | 0/3 |
| 450 N·m | 3/3 | 3/3 | 2/3 | 2/3 | 1/3 |


## 気をつけること

- 通信はこの PC の中だけに限定している（`ambac_env.bat` と `config/udp_only.xml`。UDP の 127.0.0.1 だけで、共有メモリは使わない）。ほかの PC とつなぐときは、`ambac_env.bat` の設定を外す。
- conda-forge の Windows 用の MuJoCo は 4.0 未満なので、MuJoCo だけ PyPI から入れている。
- 起動の瞬間にノードが落ちる・止まる件（F269、docs/48）は、共有メモリをやめて出なくなった（120 回中 0 回）。念のため、`process has died` と出ても、1 秒後に自動で起動し直す（3 回まで）。動作中に `attitude_node` が落ちたときは、目標を送り直す。
- 起動時の「Cannot create a symlink to latest log directory」は無害な警告。
- RViz2 を閉じるとき、題名に `*` が付いていると、表示設定を保存するか聞かれることがある。保存しなくてよい。答えるまで再生も終わらない。
- 消すときは `ros2_ws\.pixi`・`build`・`install`・`log` を削除する。

## 入出力

| 名前 | 型 | 向き | 内容 |
|---|---|---|---|
| `/joint_command` | JointState | 入 | 目標角 [rad]。変化の速さは既定で 2 rad/s まで（`max_joint_rate`） |
| `/joint_trajectory` | JointTrajectory | 入 | 関節の経路をまとめて。受けた時からたどる。`header.stamp` が経路の番号（同じ番号の送り直しは無視） |
| `/joint_trajectory_done` | Header | 出 | 終えた経路の番号（`frame_id`）と、終えた時刻（`stamp`） |
| `/cmd_vel` | Twist | 入 | 履帯の機体の速度。0.5 秒途切れると止まる。旋回は `twin_track_arm` だけ |
| `/joint_states`, `/odom`, TF `world → base`, `/clock` | — | 出 | 10 ms ごとを狙う。この PC で測ると 1 秒に約 73 通（下の注） |
| `/markers` | MarkerArray | 出 | RViz2 の表示（上の 3 回に 1 回。約 24 通/秒） |
| `/ambac_sim/reset` | Trigger | サービス | 最初の状態に戻す |

`/odom` はシミュレーターの真値で、推定値ではない。

> **送る回数の注（2026-12-24 に測定）**：タイマーは 10 ms だが、Windows のタイマーは約 16 ms おきにしか起きないことが多い。姿勢制御（`space_arm2`）を保っている間の `/joint_states` は 1 秒に 73 通、間隔は中央 16 ms・最大 25 ms だった。計算は、過ぎた実時間の分だけまとめて進めるので、シミュレーションの速さは実時間のまま（比 1.00）。受ける側は「100 Hz ちょうどで届く」と決めず、`header.stamp` の時刻を使う。

## この PC での計算の速さ（Windows、核だけ、実時間に対する倍率）

見本の動きをさせたとき。履帯の機体は、走ると接触の計算が増えて遅くなる。

| 機体 | 倍率 |
|---|---|
| `arm_only`・`tank_arm`・`tank_waist_3axis`・`biped_waist` | 約 25〜50 倍 |
| `space_arm_leg`（ループなし） | 約 32 倍 |
| `tracked_arm` | 約 1.1 倍（ほぼ限界） |
| `linked_track_arm` | 約 0.6 倍（ゆっくり進む） |
| `twin_track_arm` | 約 0.2 倍（ゆっくり進む） |

## 範囲

動くのは `configs/field/robots/` の部品表から組む機体だけ。二本脚の歩行（段階 21〜）や番外編は、それぞれのスクリプトの中にモデルと制御があるので、まだ ROS 2 につないでいない。

## 核の試験（ROS 不要）

```bash
python ros2_ws/src/ambac_sim/test/test_core.py
```

## WSL2 で動かす場合（未確認）

`ros2_ws/setup_jazzy.sh` は WSL2 + Ubuntu 24.04 用の導入スクリプト。まだ実行したことがない。
