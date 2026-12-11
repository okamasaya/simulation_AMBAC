# AMBAC Pose（仮名 ambac-app）

フリー素材の人型 3D モデルに関節単位でポーズを付け、そのポーズが物理的に成り立つか
（可動域・立てるか・保てるか）を AMBAC の判定で確かめるデスクトップアプリです。
Godot 4 で作り、最終的にはスマホへ書き出します。

- 設計書：[ポーズアプリ設計書（案 v0.1）](https://claude.ai/artifact/GUg27Y58ZfiQAF2uWayHLe)（2026-12-11 合意）
- 物理側の API 契約：ambac-py の `spec/viewer_api.md`（v0.1、WebSocket JSON-RPC）

> 置き場所について：専用の private リポジトリ `ambac-app` を作る予定です。
> 作れるまでの間、simulation_AMBAC の `apps/ambac-app/` に置いています。
> リポジトリができたら `git subtree split --prefix=apps/ambac-app` で履歴ごと移します。

## いまの段階：P1（つなぎ込み）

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
godot --headless --path . --script res://tests/backend_test.gd   # バックエンドとつないで、腕が可動域の端で止まるか
godot --path . -- --target leftUpperArm z -150 --screenshot out.png   # 目標を入れて、落ち着いたら画面を保存して終了
```

CI（`.github/workflows/ambac-app.yml`）は 1 行目を Linux で回します。2 行目は ambac-py（private）が要るので、今は手元で回します。

## フォルダ

```
project.godot
scenes/main.tscn          画面（P0 は床・光・カメラ・モデル）
scripts/main.gd           画面の組み立て、カメラ操作、バックエンドとのやりとり、起動オプション
scripts/model_loader.gd   glTF の読み込み、Skeleton3D 探し、人型ボーンの不足チェック
scripts/rig_bridge.gd     Skeleton3D ⇔ 契約の形（ボーン構造、関節角 → 回転、pose.frame の反映）
scripts/client/           AmbacClient（PC は子プロセス + WebSocket、スマホでは C ABI に差し替え）
scripts/ui/joint_panel.gd 関節パネル
assets/models/            同梱モデルと SOURCES.md（出典・ライセンス）
tools/make_mannequin.py   マネキンの生成（標準ライブラリだけ）
tests/smoke_test.gd       読み込みの確認
```

## 次：P2（判定）

ambac-py に `pose.set` / `check.stand` / `check.hold` を足し（別 PR）、重心・支持多角形・関節の色を画面に出します。
完了条件は、片足立ちで重心を外に出すと赤になること。

## ライセンス

コードは Apache-2.0（`LICENSE`）。同梱モデルは `assets/models/SOURCES.md` のとおり。
