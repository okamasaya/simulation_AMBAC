# 引き継ぎ：Maya プラグイン（2026-12-06 朝に中断）

## いまの状態（すべて main に入っている）

- Python 版（ベータ）：ambac-py の `integrations/maya`。コマンド `ambacCheck`。テスター向けの手順 `integrations/maya/BETA_TEST.md`。
  配布用 zip：`/mnt/project-files/maya-beta/ambac_maya_beta_0.0.1.dev0.zip`（手順書入り）。実際の Maya ではまだ動かしていない。
- C++ 版：ambac-cpp の `maya/`（コマンド `ambacCheckCpp`）。CI で Maya 2025.1・2026.3・2027.1 × Windows・Linux・macOS の 9 通りが組み立てに成功。Maya の中での動作は未確認。
- 計画：ambac-cpp `docs/maya_plugin_plan.md`（C1・C2 済み、C3 突き合わせ・C4 ノード版は未着手）。

## 休み明けに確認すること（ユーザーさん）

1. **Maya の使用許諾まわり**。開発キットの `Autodesk_EULA.pdf` §1.11 では、開発キットは「Maya の許諾を持つ人が自分のところで使う」もの。こちらは Maya の許諾を持っていないので、CI でできたファイルは配らない扱いにしている（まとめは `docs/maya_plugin_plan.md` の「開発キットの利用条件」。法律の助言ではない）。
   - 決めたいこと：C++ 版はテスター（Maya を持っている人）に自分で組み立ててもらうか、CI の組み立て自体を続けるか止めるか、Autodesk の開発者向けの条件（ADN など）を確かめるか。
2. Python 版のベータテストは許諾の問題に当たらない（開発キットを使わない）ので、予定どおり来週始められる。

## 次の作業の候補

- テスターからの報告を受けて直す（BETA_TEST.md の報告の型）。
- C3：同じシーンで Python 版と C++ 版の CSV を比べる（テスターの機械）。
- L2・先読みを C++ に移す（まだ Python だけ）。
- 次の F 番号は F194。
