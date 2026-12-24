# 技術報告書（LaTeX）

| 版 | PDF | ページ数 |
|---|---|---|
| 技術報告書 | [AMBAC_technical_report.pdf](AMBAC_technical_report.pdf) | 87 |
| 技術報告書（詳細版） | [AMBAC_technical_report_detailed.pdf](AMBAC_technical_report_detailed.pdf) | 159 |
| 技術報告書 第 2 段階 前編（段階 1〜39。式・手順・設定値、失敗と未解決） | [main_stage2a.pdf](main_stage2a.pdf) | 68 |
| 技術報告書 第 2 段階 後編（段階 40〜48。式・手順・設定値、失敗と未解決、今後の検証） | [main_stage2.pdf](main_stage2.pdf) | 45 |
| 学術論文（レター、格式版） | [letter/letter_formal.pdf](letter/letter_formal.pdf) | 約 6 |
| レター：腕だけで宇宙の機体の向きを変え、保つ（段階 40〜48） | [letter/letter_attitude.pdf](letter/letter_attitude.pdf) | 4 |
| 学術論文（full paper、詳細版、第 12.1 版） | [fullpaper/AMBAC_fullpaper.pdf](fullpaper/AMBAC_fullpaper.pdf) | 63 |

詳細版には、技術報告書の内容に加えて次のものを収めた。

- 基礎編（剛体力学、幾何力学入門、最適化・制御・学習）、記号表、用語集
- 各章の詳細解説（詳しい導出、数値例題、アルゴリズム、全結果の表、追加の解析、考察課題）
- 関連する研究と事例、第 2 段階の詳細計画（アセンブル・校正値・AMBAC ループによる自己同定の可能性）
- 詳しい導出、考察課題の解答の手引き、数値出力の記録（付録）

## ソースの構成

- `main.tex`：本体（技術報告書）。`main_detailed.tex` は `\DETAILED` を定義して `main.tex` を読み込み、詳細版を組む
- `main_stage2a.tex`：第 2 段階 前編。章は `stage2a/`
- `main_stage2.tex`：第 2 段階 後編の冊。章は `stage2/`（`main.tex` とは独立に組む）
- `chapters/`：`main.tex` と `main_detailed.tex` に共通の章
- `detail/`：詳細版だけに入る章・節（`\Detail{...}` で挿入）。`detail/tables/` は `tools/report_tables.py` で生成した表
- `tikz/`：模式図、`captions.tex`：図のキャプション、`references.tex`：参考文献（`tools/references.py` で生成）
- 詳細版の追加図は `../figures/detail/`（`sims/detail_figures.py` で生成）

## ビルド

TeX Live（LuaLaTeX、jlreq、tikz-3dplot、algorithmicx、tcolorbox）が必要。

```bash
cd report
```

```bash
latexmk -lualatex main.tex
```

```bash
latexmk -lualatex main_detailed.tex
```

```bash
latexmk -lualatex main_stage2a.tex
latexmk -lualatex main_stage2.tex
```

参考文献や表を更新したときは、リポジトリのルートで次を実行してから組み直す。

```bash
python tools/references.py
```

```bash
python tools/report_tables.py
```

### full paper（詳細版）

tex は版ごとに別のファイル（`fullpaper/AMBAC_fullpaper_v1.tex`, `_v2`, ...）として残し、PDF は `AMBAC_fullpaper.pdf` に上書きする。
レター（`letter/letter_formal.tex`）を土台に、シミュレーション場の全段階、校正の誤差評価の全体、失敗の記録（docs/13 §13.5）、3 層目の照合の計画を加えた版。第 12 版からは、技術者・利用者向けの早見（第 2 節）と、宇宙の姿勢制御・ROS 2・Maya の部を含む。

```bash
cd report/fullpaper
```

```bash
latexmk -lualatex -jobname=AMBAC_fullpaper AMBAC_fullpaper_v12.tex
```
