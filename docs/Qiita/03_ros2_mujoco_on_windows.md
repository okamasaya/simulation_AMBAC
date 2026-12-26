---
title: Windows 11 に WSL なしで ROS 2 Jazzy を入れ、MuJoCo を実時間で動かす：Pixi での導入から、つまずいた所 7 つまで
tags:
  - ROS2
  - Windows
  - MuJoCo
  - Python
  - ロボティクス
private: false
updated_at: ''
id: null
organization_url_name: null
slide: false
ignorePublish: false
---

<!-- メモ: 画像は raw.githubusercontent.com の main を指しているので、Qiita に上げるときは画像をアップロードして差し替えてもよい。 -->

# はじめに

以前の記事（[「CPU だけのフィジカル AI の実証から製品版へ」](QIITA_URL_01)）のロードマップでは、ROS 2 を「機材待ちで保留」にしていました。WSL2 か Linux の PC が要ると思っていたからです。

調べてみると、**Windows 11 に直接入りました**。管理者権限も再起動も Visual Studio も要りません。この記事では、その入れ方と、MuJoCo（物理エンジン）のシミュレーションを ROS 2 のノードにして実時間で動かす方法を書きます。後半は、実際につまずいた所と直し方です。

最後まで進むと、たとえばこんなものが動きます。

![ROS 2 で動かして記録した、ヨー 90° の動き](https://raw.githubusercontent.com/okamasaya/simulation_AMBAC/main/figures/field/gifs/field48_ros_yaw90.gif)
*宇宙に浮いたロボットです。噴射もコマも使わず、**腕を輪のように動かした反動だけ**で、目標の向き（緑の箱）を向きます。2 倍速。箱に棒が 2 本付いただけの素朴なモデルです。RViz2 の画面ではなく、5 章の方法で記録した動きを MuJoCo で描いています*

:::note info
物理の計算の部分は**配布を予定していて、いまは検証中**です。名前と配布の方法は、お知らせできるようになったら告知します。作り方について**コメントやご意見をいただけると嬉しい**です。
:::

## この記事のまとめ

- **Pixi ＋ RoboStack** で、ROS 2 Jazzy と RViz2 が Windows 11 で動く（ディスク約 4.4 GB。GPU なし、Intel UHD 730、メモリ 16 GB で確認）
- 約 65 行で、MuJoCo の振り子を `/joint_states` に 100 Hz で流すノードが書ける
- Windows の ROS 2 では、10 ms のタイマーが **10 ms では来なかった**（実測で 1 秒に約 69 回）。遅れた分を取り戻す作りにする
- 動きの「形」が大事なら、関節の角度を細切れに送らず、**経路をまとめて 1 通で送る**
- 記録した動きは、ROS も MuJoCo もない所（Maya など）へ JSON で渡せる

確かめたのは 2026 年 12 月、1 台の PC だけです。

# 1. 入れる

Pixi は、フォルダごとに環境を作るパッケージ管理の道具です。PowerShell で入れます。

```powershell
winget install prefix-dev.pixi
```

新しい PowerShell を開き、作業用のフォルダに、次の内容の `pixi.toml` を置きます。

```toml
[workspace]
name = "ros2_win"
channels = ["https://prefix.dev/robostack-jazzy", "https://prefix.dev/conda-forge"]
platforms = ["win-64"]

[dependencies]
ros-jazzy-desktop = "*"
colcon-common-extensions = "*"
numpy = "*"
scipy = "*"

[pypi-dependencies]
mujoco = ">=4.0"

[activation.env]
PYTHONUTF8 = "1"
ROS_AUTOMATIC_DISCOVERY_RANGE = "LOCALHOST"
```

```powershell
pixi install
```

```powershell
pixi run rviz2
```

RViz2 の窓が開けば成功です。以後、ROS 2 のコマンドは全部 `pixi run` を付けて実行します。

- `mujoco` だけ PyPI から入れているのは、conda-forge の Windows 版が 4.0 より古かったからです（2026-12-18 時点）
- `ROS_AUTOMATIC_DISCOVERY_RANGE = "LOCALHOST"` は、通信をこの PC の中だけにする設定です。ほかの PC とつなぐときは外します

# 2. MuJoCo を ROS 2 のノードにする

最小の例です。長さ 0.5 m の棒の振り子を実時間で進め、`/joint_states` に 100 Hz で流します。

```python:mini_sim_node.py
"""MuJoCo の振り子を実時間で進め、/joint_states を 100 Hz で出す最小のノード."""
import time

import mujoco
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState

PERIOD = 0.01      # 100 Hz
XML = """
<mujoco>
  <option timestep="0.001" integrator="RK4"/>
  <worldbody>
    <body>
      <joint name="hinge" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.02" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""


class MiniSim(Node):
    def __init__(self):
        super().__init__("mini_sim")
        self.m = mujoco.MjModel.from_xml_string(XML)
        self.d = mujoco.MjData(self.m)
        self.d.qpos[0] = 0.5                               # 始めの角度 [rad]
        self.pub = self.create_publisher(JointState, "/joint_states", 10)
        self.t0 = time.monotonic()
        self.n = 0                                         # これまでに出した数
        self.create_timer(PERIOD, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def tick(self):
        # タイマーは 10 ms ちょうどには来ない。遅れた分は、まとめて進めて 1 つずつ出す
        while self.n * PERIOD <= time.monotonic() - self.t0:
            while self.d.time < self.n * PERIOD - 1e-9:
                mujoco.mj_step(self.m, self.d)
            self.publish()
            self.n += 1

    def publish(self):
        msg = JointState()
        msg.header.stamp = Time(nanoseconds=round(self.d.time * 1e9)).to_msg()   # シミュレーションの時刻
        msg.name = ["hinge"]
        msg.position = [float(self.d.qpos[0])]
        msg.velocity = [float(self.d.qvel[0])]
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = MiniSim()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
```

```powershell
pixi run python mini_sim_node.py
```

別の PowerShell から、流れているかを見ます。

```powershell
pixi run ros2 topic echo /joint_states --once
```

手元では、メッセージの時刻はすべて 10 ms 刻みで、振り子の周期は 1.192 秒でした。理論値 1.193 秒とも合います。

# 3. 例：腕だけで向きを変える、宇宙のロボット

冒頭の動画の、宇宙に浮いたロボットも、これと同じ作りで動かしています。

```
シミュレーターのノード ── /joint_states・/odom ──▶ 姿勢のノード ◀── /target_attitude（目標の向き）
        ▲                                              │
        └── /joint_trajectory（腕の 1 周分の経路）──────┘
```

コードは公開しているので、手元でも動かせます。

```powershell
git clone https://github.com/okamasaya/simulation_AMBAC
```

```powershell
cd simulation_AMBAC\ros2_ws
```

```powershell
pixi install
```

```powershell
pixi run colcon build --base-paths src
```

```powershell
pixi run ros2 launch ambac_sim attitude.launch.py
```

最初の起動では、腕の動かし方の候補の表を作ります（手元では約 1 分）。その前に下の目標を送ると、コマンドはノードの準備ができるまで待ってから送ります。RViz2 にロボットが出たら、別の PowerShell の `ros2_ws` から、ヨー 90° の目標を送ります。

```powershell
pixi run ros2 topic pub --once /target_attitude geometry_msgs/msg/QuaternionStamped "{header: {frame_id: world}, quaternion: {z: 0.7071068, w: 0.7071068}}"
```

4〜5 周、約 20 秒で目標を向き、その後も向きを保ち続けます。姿勢のノードの記録（「届いた（4 周、残り 0.39°）」など）は、画面ではなく `~/.ros/log` のファイルに出ます。起動のときに付けられる主な設定です。

| 設定 | 既定 | 意味 |
|---|---|---|
| `corridor_deg:=5.0` | 5.0 | まっすぐ回る道筋からの、寄り道の上限（度）。0 で制限なし |
| `spin:='[0.3, 0.3, 0.3]'` | 0 | 始めに残っている胴体の回転（度/秒） |
| `hold:=false` | true | 届いた後、向きを保つかどうか |

どうやって腕の動かし方を選んでいるかは、Zenn に書きます（[腕だけで好きな向きに向ける](ZENN_URL_16)、[ROS 2 の実時間と Maya](ZENN_URL_17)）。

# 4. つまずいた所と直し方

## 4.1 Git Bash が、トピックの名前を書き換える

Git Bash で `/ambac_sim/reset` のような名前を渡すと、Windows のファイルのパスに変えられてしまいます。**ROS 2 のコマンドは PowerShell で**実行します。

## 4.2 10 ms のタイマーが、10 ms では来ない

最初に書いた見本は、「10 ms のタイマーが来るたびに 1 通出す」作りでした。測ると **1 秒に 68〜70 通**しか出ていません。時計の種類を `STEADY_TIME` に変えても同じでした。タイマーの間隔は揺れるもの、と考えた方が安全です。

2 章のコードは、「始めからの時間なら、何通出ているはずか」を数えて、**遅れた分を取り戻します**。時刻の欄には、届いた時の時計ではなくシミュレーションの時刻を入れます。これで、時刻はちょうど 10 ms 刻みになりました。ただし、実際に届くのは 2 通まとめて、ということがあります。

## 4.3 角度を細切れに送ると、途切れたときに動きの形が崩れる

最初は、関節の目標角を 10 ms ごとに送っていました。すると、6 回のうち 1 回だけ、5 周で済むはずが 22 周かかりました。指令の届き方だけを変えて計算すると、0.3〜0.4 秒ごとにしか届かない場合と似た減り方です。腕が**輪の角を近道**して、胴体があまり回らなかったようです。

後から当時のログを見直すと、本当に途切れていました。通信部品 Fast DDS の**共有メモリの受け口**が、約 0.33 秒ごとにしかデータを渡さなくなっていたとみられます（わざとその状態を作ると、ほぼ同じ動きになりました。自然に起きるきっかけは分かっていません）。共有メモリを使わない設定は、下の「まだできていないこと」に書きました。送り方の弱点は、次のように除けます。

- 1 周の経路を `/joint_trajectory` に **1 通で**送り、受けた側が自分の時計でたどる
- 受けた側は「終えた経路の番号」を**繰り返し**流す（1 通が消えても伝わる）
- 知らせが来なければ、同じ番号で送り直す。受けた側は、同じ番号の 2 通目を無視する

| ヨー 90° | 角度を細切れに | 経路を 1 通で |
|---|---|---|
| 途切れなし | 5 周・20.1 秒 | 5 周・20.9 秒 |
| 0.4 秒ごとにしか届かない | 60 秒で届かず | **5 周・22.1〜22.5 秒** |

## 4.4 重い計算を、受け取る関数の中でしない

次の動きを選ぶ計算には、最大 0.7 秒かかります。これを受信の関数の中で行うと、その間ノードは何も受け取れません。**別のスレッドで計算し、今の動きの間に次を用意**します。今の動きが終わったら、予測した向きと測った向きを比べ、差が 1° 以内なら、用意した計画を使います。

間に合わずに腕を止めて待つときは、**待つ前に測った向きを使わない**でください。残った回転で、待つ間にも向きが 1〜4° 変わっていました。動き出す時刻を先に決め、その時刻の向きで計画すると直りました。

測った向きに雑音があると、この比較が外れて、良い計画まで捨てていました。ジャイロで進めた向きに、新しい測定との差を 1 割だけ足す（相補フィルター）と、計画のやり直しは 22 回から 1 回に減りました。

:::note info
その後、ジャイロの一定の偏りも推定する小さなカルマンフィルタに替えました。この先は、以前の記事でも紹介した自作パッケージ [UC_AutoMaiL](https://pypi.org/project/UC_AutoMaiL/) のフィルタでも試すつもりです。
:::

## 4.5 データの場所を、ソースの位置から決めない

`colcon build` の後のノードは、`install/` に**写したファイル**から動きます。`Path(__file__).parents[3]` のようにデータの場所を決めていたため、違うフォルダに候補の表を作り直し、起動に 25 秒かかっていました。場所は、設定や環境変数で渡すのが確実です。

## 4.6 記録を「前から 10 ms たったら残す」で間引かない

周期が揺れると、9.9 ms で来た記録が捨てられ、次は 20 ms 後になります。ロボットの動きの記録では、約 5 個に 1 個を失い、表示と最大 6.5 mm ずれました。**決まった時刻の区切り**で選びます。

```python
def thin_grid(t, dt):
    """決まった時刻の区切りをまたいだら残す（t は numpy の配列、秒）"""
    k = np.floor((t - t[0]) / dt + 0.5)
    return [0] + [i for i in range(1, len(t)) if k[i] > k[i - 1]]
```

100 Hz に ±1 ms の揺れを付けた 4000 個で試すと、差で判断する方法では 2514 個に減り、区切りで判断すると 4000 個すべてが残りました。

## 4.7 角度 3 つに直すときは、回す順番を選ぶ

Maya などのアニメーションのキーは、四元数ではなく 3 つの角度です。真ん中の角度が ±90° に近づくと、残りの 2 つが決まらなくなります（ジンバルロック）。動き全体を見て、余裕のある順番を選びます。

```python
from itertools import permutations
import numpy as np
from scipy.spatial.transform import Rotation

R = Rotation.from_quat(motion["base_quat"])          # 並びは x, y, z, w
for order in permutations("XYZ"):
    middle = np.degrees(R.as_euler("".join(order))[:, 1])
    print("".join(order), f"±90° までの余裕 {90 - np.abs(middle).max():.1f}°")
```

ピッチ 90° の記録で試した結果です。

```text
XYZ ±90° までの余裕 0.1°
XZY ±90° までの余裕 90.0°
YXZ ±90° までの余裕 90.0°
YZX ±90° までの余裕 90.0°
ZXY ±90° までの余裕 90.0°
ZYX ±90° までの余裕 0.1°
```

大文字の `XYZ` は、SciPy では「動く軸のまわりに順に回す」意味です。ほかの道具では**文字の並びが逆の意味になる**ことがあるので、必ず 1 つの姿勢で確かめてください。

# 5. 動きを JSON に記録して、Maya へ

姿勢制御を動かしながら、別の PowerShell で記録します。

```powershell
pixi run ros2 run ambac_sim record_motion recordings/yaw90.json --seconds 30
```

ロボットの形（箱・球・円柱）も一緒に入るので、読む側に設計図は要りません。普通の JSON なので、Python ならこれだけで読めます。

```python
import json

motion = json.load(open("recordings/yaw90.json", encoding="utf-8"))
print(motion["joints"], len(motion["time"]), "個の時刻")
print(motion["base_quat"][-1])      # 最後の胴体の向き（x, y, z, w）
```

長さは m、角度は rad、時刻は秒、z が上です。形式の説明は、[リポジトリの docs/49](https://github.com/okamasaya/simulation_AMBAC/blob/main/docs/49_ros2_to_maya.md) にあります。

これを読んで Maya のキーフレームにするプラグインは、**試験版を作っている途中**です。Maya の代わりに書いた部品での試験は通りましたが、**本物の Maya ではまだ動かしていません**。動いたら、使い方を別の記事に書きます。

# まだできていないこと

- 実機とはつないでいません。全部シミュレーションです
- 4.3 の「途切れ」が自然に起きるきっかけは分かっていません。ノードを同時に起動すると、まれに 1 つが落ちるか止まることもありました。場所はどちらも Fast DDS の共有メモリです。この記事の `LOCALHOST` の設定では、共有メモリが使われます。困ったときは、[UDP だけでつなぐ設定ファイル](https://github.com/okamasaya/simulation_AMBAC/blob/main/ros2_ws/config/udp_only.xml)を `FASTRTPS_DEFAULT_PROFILES_FILE` で指し、`ROS_AUTOMATIC_DISCOVERY_RANGE` を `SYSTEM_DEFAULT` にすると避けられます（6 ノード同時の起動 120 回で、失敗が 6 回から 0 回になりました）。Fast DDS の不具合そのものを直したわけではありません
- ほかの PC、ほかの GPU、Windows 10 では試していません
- Maya への生中継はできません（記録した動きの再生だけです）

# おわりに

「ROS 2 は Linux が要るから」と後回しにしていましたが、Windows の PC 1 台で、シミュレーター・制御・表示まで動きました。同じ理由で止まっている方の役に立てば嬉しいです。

Windows の ROS 2 で、タイマーをもっと正確にする方法や、データが約 0.33 秒ごとにまとめて届いた経験をお持ちの方は、ぜひコメントで教えてください。

## リンク

- コードと記録：[GitHub okamasaya/simulation_AMBAC](https://github.com/okamasaya/simulation_AMBAC)（入れ方の詳細は `docs/ROS2_SETUP.md`、見本のコードは `docs/Qiita/tools/03_*.py`）
- 前回までの Qiita の記事：[1 本目：実証から製品版へ](QIITA_URL_01)、[2 本目：写真からポーズを写す](QIITA_URL_02)
- [RoboStack](https://robostack.github.io/)、[Pixi](https://pixi.sh/)、[MuJoCo](https://mujoco.org/)、[ROS 2 Jazzy](https://docs.ros.org/en/jazzy/)
