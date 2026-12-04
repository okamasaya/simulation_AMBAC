# ambac-rs

AMBAC の物理 AI ツールキットの、核から独立した道具（Rust）です。センサーの受信・記録・再生を受け持ち、物理や推定の計算は持ちません（それは [ambac-cpp](../ambac-cpp) だけに置きます）。

> 状態：M0（骨組み）。いまは phyphox（iPhone）の CSV を読んで要約するだけです。

```bash
cargo test
cargo run --bin ambac-rec -- data.csv
```

予定：phyphox のリモートアクセスからの実時間の受信と記録、記録した値を ambac の核に流し直す再生（番外編 01 のアルミ棒と iPhone の振り子が最初の入力）。

## ライセンス

Apache-2.0。詳しくは [LICENSE](LICENSE) と [NOTICE](NOTICE)。
