# AMBAC Pose（仮名 ambac-app）

フリー素材の人型 3D モデルに関節単位でポーズを付け、そのポーズが物理的に成り立つか
（可動域・立てるか・保てるか）を AMBAC の判定で確かめるデスクトップアプリです。
Godot 4 で作り、最終的にはスマホへ書き出します。

- 設計書：[ポーズアプリ設計書（案 v0.1）](https://claude.ai/artifact/GUg27Y58ZfiQAF2uWayHLe)（2026-12-11 合意）
- 物理側の API 契約：ambac-py の `spec/viewer_api.md`（v0.1、WebSocket JSON-RPC）

> 置き場所について：専用の private リポジトリ `ambac-app` を作る予定です。
> 作れるまでの間、simulation_AMBAC の `apps/ambac-app/` に置いています。
> リポジトリができたら `git subtree split --prefix=apps/ambac-app` で履歴ごと移します。

## いまの段階：P0（下準備）

- Godot 4.8-stable に固定
- 同梱モデル：自作のマネキン `assets/models/mannequin.glb`（CC0、人型ボーン 24 本）
- 起動するとモデルを床の上に表示。右ドラッグで回転、ホイールでズーム

![P0 の画面](docs/images/p0_mannequin.png)

## 動かし方

1. [Godot 4.8-stable](https://godotengine.org/download) を入れる（Windows は zip を展開するだけ）
2. Godot を起動し、「インポート」でこのフォルダの `project.godot` を開く
3. F5 で実行

自分のモデルを開く（glTF / GLB）：

```
godot --path . -- --model C:/models/my_model.glb
```

## 確認（人の操作なし）

```
godot --headless --path . --script res://tests/smoke_test.gd    # 同梱モデルが読めて人型ボーンがそろうか
godot --path . -- --screenshot out.png                           # 画面を 1 枚保存して終了
```

CI（`.github/workflows/ambac-app.yml`）は上の 1 行目を Linux で回します。

## フォルダ

```
project.godot
scenes/main.tscn          画面（P0 は床・光・カメラ・モデル）
scripts/main.gd           画面の組み立て、カメラ操作、--model / --screenshot
scripts/model_loader.gd   glTF の読み込み、Skeleton3D 探し、人型ボーンの不足チェック
scripts/client/           AmbacClient（P1 で追加：WebSocket、のちに C ABI）
scripts/ui/               関節パネル・判定バー（P2〜P3）
assets/models/            同梱モデルと SOURCES.md（出典・ライセンス）
tools/make_mannequin.py   マネキンの生成（標準ライブラリだけ）
tests/smoke_test.gd       読み込みの確認
```

## 次：P1（つなぎ込み）

`AmbacClient` から `ambac_py.server` を子プロセスで起動し、`model.load` と `pose.target` を通します。
完了条件は、スライダーで腕を回すと画面の腕が可動域で止まること。

## ライセンス

コードは Apache-2.0（`LICENSE`）。同梱モデルは `assets/models/SOURCES.md` のとおり。
