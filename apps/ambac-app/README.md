# AMBAC Pose（仮名 ambac-app）

フリー素材の人型 3D モデルに関節単位でポーズを付け、そのポーズが物理的に成り立つか
（可動域・立てるか・保てるか）を AMBAC の判定で確かめるデスクトップアプリです。
Godot 4 で作り、最終的にはスマホへ書き出します。

- 設計書：[ポーズアプリ設計書（案 v0.1）](https://claude.ai/artifact/GUg27Y58ZfiQAF2uWayHLe)（2026-12-11 合意）
- 物理側の API 契約：ambac-py の `spec/viewer_api.md`（v0.1、WebSocket JSON-RPC）

> 置き場所について：専用の private リポジトリ `ambac-app` を作る予定です。
> 作れるまでの間、simulation_AMBAC の `apps/ambac-app/` に置いています。
> リポジトリができたら `git subtree split --prefix=apps/ambac-app` で履歴ごと移します。

## いまの段階：P3（仕上げ、v0.1）

- **画面上で回す**：関節の近くをクリックすると選ばれ、色の輪（x 赤・y 緑・z 青）が出ます。輪をドラッグすると、その軸で回ります。右ドラッグはカメラ
- **ポーズの保存・読み込み**：上のボタンから JSON に保存し、あとで読み込めます（形式は下）。同じボーン構成の別モデルにも読み込めます
- **モデルを開く**：自分の glTF / GLB を開くと、物理側にも送り直します
- **素材の出典**：同梱モデルの出典とライセンス（`assets/models/SOURCES.md`）を表示します

![P3 の画面：輪で左上腕を回せる。片足で右腕を下ろすと、重心がわずかに外へ出て赤（−0.4 cm）](docs/images/p3_gizmo_pose.png)

ポーズのファイル（例：[docs/sample_pose_one_leg.json](docs/sample_pose_one_leg.json)）：

```json
{"format": "ambac-pose", "version": 1, "model": "mannequin",
 "angles": {"leftUpperLeg": {"x": -1.2217}, "spine": {"z": 0.4014}},
 "bones":  {"leftUpperLeg": [-0.5736, 0, 0, 0.8192], "spine": [0, 0, 0.1994, 0.9799]}}
```

`angles` は関節角 [rad]（スライダーの値）、`bones` は `pose.set` と同じボーンのローカル回転 `[x,y,z,w]` です。読み込みは `angles` を使います。

## P2（判定）で入ったもの

- スライダーで関節を回すと、姿勢はすぐにその形になります（可動域の外は端に寄せる）。手を止めると判定が走ります
- **立てるか**：体を床に下ろしたとき、重心（玉と下ろした線）が支えの範囲（床の線）の中なら緑、外なら赤
- **保てるか**：腰を支えた状態で姿勢を保つのに要るトルクが、関節ごとのトルク上限の何割か（関節の玉：緑 50 % 未満、黄 50〜100 %、赤 100 % 超）
- 下の行に、重心の余裕と、一番きつい関節が出ます
- 物理側は ambac-py の契約 v0.2（`pose.set` / `check.stand` / `check.hold`）が要ります（ambac-py PR #16）

| 片足（左膝を上げる）：重心が右足の外で赤 | 胴を軸足の側へ傾けると、重心が足の上に入って緑 |
| --- | --- |
| ![片足で倒れる](docs/images/p2_one_leg_falls.png) | ![傾けると立てる](docs/images/p2_one_leg_lean_stands.png) |

## P1（つなぎ込み）で入ったもの

- Godot 4.8-stable に固定
- 同梱モデル：自作のマネキン `assets/models/mannequin.glb`（CC0、人型ボーン 24 本）
- 起動すると AMBAC のバックエンド（`ambac_py.server`）を裏で起動し、モデルのボーン構造を送ります
- 右の関節パネルでボーンを選び、x / y / z のスライダーで回します。スライダーは ±180° まで動きますが、
  体は可動域の端で止まります（物理で目標を追いかけるため）。端の外に入った関節は下の行に出ます
- 右ドラッグでカメラを回転、ホイールでズーム

![P1 の画面：左上腕を -150° に回そうとしても、可動域の端（-90° 付近）で止まる](docs/images/p1_arm_stop.png)

開発記録（うまくいかなかったことを含む）：[docs/DEVLOG.md](docs/DEVLOG.md)

## 動かし方

1. [Godot 4.8-stable](https://godotengine.org/download) を入れる（Windows は zip を展開するだけ）
2. ambac-py をサーバー機能つきで入れる（Python 3.11 以上）：
   ```
   cd C:\Users\<you>\Git\ambac-py
   python -m pip install -e ".[server]"
   ```
   別の Python を使うときは、環境変数 `AMBAC_PYTHON` にその python.exe の場所を入れます
3. Godot を起動し、「インポート」でこのフォルダの `project.godot` を開く
4. F5 で実行

自分のモデルを開く（glTF / GLB）：

```
godot --path . -- --model C:/models/my_model.glb
```

## 確認（人の操作なし）

```
godot --headless --path . --script res://tests/smoke_test.gd     # 同梱モデルが読めて人型ボーンがそろうか
godot --headless --path . --script res://tests/gizmo_test.gd     # 輪のドラッグの角度、関節の軸
godot --headless --path . --script res://tests/autorig_test.gd   # 骨組みアシスタント（骨のない像に骨を入れる）
godot --headless --path . --script res://tests/massprops_test.gd # 体積・重心・慣性の測り方
godot --headless --path . --script res://tests/backend_test.gd   # バックエンドとつないで、可動域・立てるか・保てるか・荷重移動
godot --path . -- --target leftUpperArm z -150 --screenshot out.png   # 姿勢を入れて、判定が出たら画面を保存して終了
godot --path . -- --pose leftUpperLeg:x:-70,leftLowerLeg:x:70 --screenshot out.png   # 複数の関節
godot --path . -- --pose ... --save-pose p.json      # 最初の判定のあとに保存
godot --path . -- --load-pose p.json --screenshot out.png
godot --path . -- --path-keys rest,docs/kick_prep/B_shift_1.json,docs/kick_prep/B_shift_2.json --record frames/   # キーの列を再生して 1 歩ごとに PNG
ffmpeg -framerate 8 -i frames/frame_%03d.png -pix_fmt yuv420p motion.mp4   # PNG を動画に
```

CI（`.github/workflows/ambac-app.yml`）は 1〜2 行目を Linux で回します。3 行目は ambac-py（private）が要るので、今は手元で回します。

## フォルダ

```
project.godot
scenes/main.tscn          画面（P0 は床・光・カメラ・モデル）
scripts/main.gd           画面の組み立て、カメラ操作、バックエンドとのやりとり、起動オプション
scripts/model_loader.gd   glTF の読み込み、Skeleton3D 探し、人型ボーンの不足チェック
scripts/rig_bridge.gd     Skeleton3D ⇔ 契約の形（ボーン構造、関節角 → 回転、pose.frame の反映）
scripts/client/           AmbacClient（PC は子プロセス + WebSocket、スマホでは C ABI に差し替え）
scripts/ui/joint_panel.gd 関節パネル
scripts/ui/judge_view.gd  判定の表示（支えの範囲・重心・関節の玉）
scripts/ui/rig_assistant.gd 骨組みアシスタントの画面
scripts/auto_rig.gd       骨のないモデルに骨を入れる
scripts/mass_props.gd     体積から骨ごとの重さ・重心・慣性を測る
scripts/ui/weight_shift.gd 荷重移動の道すじ（2 つのポーズの間）
scripts/ui/photo_panel.gd  見本の写真と、読んだ点の表示（v0.4）
scripts/ui/rotate_gizmo.gd 関節を選んで輪で回す
scripts/pose_file.gd      ポーズの保存・読み込み
assets/models/            同梱モデルと SOURCES.md（出典・ライセンス）
tools/make_mannequin.py   マネキンの生成（標準ライブラリだけ）
tests/smoke_test.gd       読み込みの確認
tests/data/               試験用の合成データ（写真から作ったものは入れない）
export_presets.cfg        Windows の書き出し設定
dist/windows/             Windows 版の zip に入れる説明（README_JA.txt）
```

## Windows ドラフト版（zip）

Python なしで動く zip を、ambac-py（非公開）の GitHub Actions「windows-app」が作ります（Actions の画面の成果物
`AMBAC_Pose_windows_draft`、30 日）。展開して `AMBAC Pose.exe` を起動します。使い方は zip の中の `README_JA.txt`
（`dist/windows/README_JA.txt`）。アプリは隣の `backend/ambac-server.exe` を自動で使います。

## v0.2（作業中）

- **関節の色の切り替え**：上の「関節の色」ボタンで、玉の色を「トルクの負担」と「可動域の余裕」で切り替えます。
  可動域の余裕は、休み姿勢からその端までの距離に対して残りが 10 % 未満なら赤、30 % 未満なら黄です（まっすぐのひざ・ひじは赤にしません）。
  コマンドラインでは `-- --color rom`。
- CI で macOS（Apple Silicon）でも読み込みと輪の計算を確かめています。
- **骨組みアシスタント**：自分で撮影した 3D モデルなど、骨のないモデルを開くと出ます。T ポーズのモデルで、頭のてっぺん・首の付け根・
  肩・ひじ・手首・脚の付け根・ひざ・足首の 14 か所を順にクリックし、「骨を入れて保存」で GLB に保存すると、そのまま動かせます。
  モデルは上が +Y、正面が +Z（こちら向き）で置いてください。撮影したモデルは重いので、先に Blender などでポリゴンを減らすのがおすすめです。

- **重さを体積から**：上の「重さ」ボタンで「平均値」（身長からの人の平均）と「体積から」（モデルの形から測る）を切り替えます。
  骨組みアシスタントで骨を入れたモデルは、自動で「体積から」になります。表面に穴が多いモデルは測れないので、平均値に戻ります。
  コマンドラインでは `-- --mass volume`。バックエンドは ambac-py の約束 v0.3 以降が必要です。

- **荷重移動の道すじ**：始めと終わりのポーズを「始めに記録」「終わりに記録」で残し（始めを記録しなければ休み姿勢から）、
  「荷重移動を見る」を押すと、間を 40 歩に区切って立てるかを調べます。全部を同時に動かす／上体を先に／脚を先に、の 3 通りを比べ、
  はみ出しが一番少ない動かし方を見せます。床に重心の道すじ（緑・赤）、片足に乗った所（青い輪）、はみ出し始めた所（赤い×）を描きます。
  下のつまみと「再生」で動かせます。勢いはまだ入っていません（止まった姿勢の連なり）。

- **見本の写真から**（v0.4）：上の「見本の写真から」で人の写っている写真を選ぶと、その姿勢をモデルに写します（MediaPipe Pose）。
  左上に写真と読んだ点が出て、下に「どこがどれだけずれたか」「可動域の端で止まった関節」「見えなかった手足」が出ます。そこから手で直してください。
  コマンドラインでは `-- --photo <画像>`。バックエンドに `pip install "ambac-py[photo]"`（ambac-py の約束 v0.4 以降）が要ります。
  Linux では `apt install libegl1 libgles2` も要ります。初回は MediaPipe のモデルファイル（9 MB）を取りに行きます。
  1 枚の写真なので、奥行き・隠れた手足・腕のねじれは読めません（`docs/DEVLOG.md` の v0.4）。
- **見本の動画から**（v0.4）：動画を選ぶと、1 秒に 10 コマずつ姿勢を写し、コマごとに「立てるか」を判定します。下の「動画」の
  再生バーでコマを動かせます（左上に動画のコマ）。点の揺れは前後 0.3 秒でならします。1 コマ約 1 秒かかります（10 秒の動画で 2 分ほど）。
  コマンドラインでは `-- --video <動画>`。

![荷重移動：上体を先に動かすと、最後まで支えの中で片足立ちになれる](docs/images/v02_shift_upper_first.png)
![骨組みアシスタント：クリックした所の体の中心に印が付く](docs/images/v02_rig_assistant.png)
![骨を入れた像をポーズさせたところ](docs/images/v02_rig_posed.png)
![同じポーズでも、体積から測ると立てる（平均値では倒れる）](docs/images/v02_mass_volume.png)

![可動域の余裕：左ひじを 135° 曲げると赤（あと 10°）、右手首は黄](docs/images/v02_rom_margin.png)

このあと：2D キャラクター、IK の検討。重力ありで「手を離す」再生は、立ち続けるためのバランス制御が要るので後回しにしました（`docs/DEVLOG.md` の F216）。
その後、ambac-cpp の C ABI を GDExtension で包んで Android へ書き出します。

## ライセンス

コードは Apache-2.0（`LICENSE`）。同梱モデルは `assets/models/SOURCES.md` のとおり。
