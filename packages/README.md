# packages：AMBAC の物理 AI ツールキット（M0 の骨組み）

設計は Claude Doc「AMBAC 物理AIシミュレーター パッケージ化ロードマップ」（2026-12-04 合意）。言語ごとに 3 つに分け、それぞれ自分のリポジトリに移す予定です。移すまでの間、ここで育てます（`git subtree split --prefix=packages/ambac-py` などで履歴ごと移せます）。

| フォルダ | 言語 | 中身 | 配布名 |
| --- | --- | --- | --- |
| [ambac-py](ambac-py) | Python | 使う人の入口（Geant4 風のクラス）、解析、UC-AutoMaiL との連携 | PyPI `ambac` |
| [ambac-cpp](ambac-cpp) | C++20 | 重い核（エンジンの中や 1 kHz で回る処理）と C ABI | 共有ライブラリ、PyPI `ambac-core`（M3） |
| [ambac-rs](ambac-rs) | Rust | 核から独立した道具（センサーの受信・記録・再生） | crate `ambac-rs` |

ライセンスは 3 つとも Apache-2.0（各フォルダの LICENSE と NOTICE）。研究の記録・論文・記事は、これまでどおりこのリポジトリ（simulation_AMBAC）に置きます。

## 試し方

```bash
# Python
cd packages/ambac-py && pip install -e ".[test]" && pytest
# C++
cd packages/ambac-cpp && cmake -S . -B build && cmake --build build && ctest --test-dir build
# Rust
cd packages/ambac-rs && cargo test
```
