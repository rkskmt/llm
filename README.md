# LLM Lectures

次の1文字の予測から小さな GPT の実装まで、Transformer と言語モデルを扱う Quarto スライド。
[AI Lectures](https://rkskmt.github.io/ai-lectures/)（分類→勾配降下→NN→MNIST自作）の続編。

🔗 **ライブ版 → https://rkskmt.github.io/llm/**

## セットアップ

### 必要なもの

- [Quarto](https://quarto.org/docs/get-started/) (>= 1.8)
- conda (Miniconda / Anaconda)

### ワンコマンドセットアップ

```bash
python setup.py
conda activate llm
```

`setup.py` が以下をまとめて行う：
- `environment.yml` に基づく conda 環境 `llm` の作成・更新
- `QUARTO_PYTHON` 自動設定の activate フック

Windows でも同じコマンドで動く（`conda` が使えるシェル — Miniforge Prompt、または `conda init powershell` 後の PowerShell — で実行）。Linux との違い：
- `d2` は conda-forge ではなく公式リリースから環境内（`Library\bin`）に入れる。conda-forge のパッケージはライセンスファイルにシンボリックリンクを含み、開発者モードか管理者権限がないと conda が展開に失敗するため
- `QUARTO_PYTHON` は activate フックではなく `conda env config vars` で設定する

### ローカルプレビュー

```bash
quarto preview --port 4322
```

CSS・テーマの見た目だけを素早く確認するときは、対象デッキ1本に絞り、
Pythonセルを実行しない軽量プレビューを使う：

```bash
tools/preview-style attention-qkv.qmd
```

このモードでは計算セルの出力を生成しない。コードや図の変更を確認するときは
通常の `quarto preview`、公開前は `quarto render` を使う。

### ビルド・デプロイ

```bash
quarto render            # _site/ に出力
quarto publish gh-pages --id gh-pages --no-render  # 今ある _site/ を GitHub Pages へデプロイ
```

## データ

- `data/chimei.csv` — 全国の市区町村名の「よみがな」。出典：地方公共団体情報システム機構の全国地方公共団体コード。再生成は `tools/fetch_chimei.py`
- `data/neko.txt` — 夏目漱石『吾輩は猫である』本文（青空文庫、ルビ・注記除去済み）。再生成は `tools/fetch_neko.py`
- `data/followers.csv` — X（旧 Twitter）のフォロワー数ごとのアカウント数（`scaling-appendix.qmd` でべき乗則の図に使う）。出典：[SNAP Higgs Twitter Dataset](https://snap.stanford.edu/data/higgs-twitter.html)（De Domenico ほか、2013）のフォロー関係を集計。再生成は `tools/fetch_followers.py`
- `data/runs/` — 参照実装（`tools/refimpl/`）の学習ログ・生成サンプル。スライドはここを読む

## 参照実装

`tools/refimpl/` に講義全体の到達点である文字レベルGPT（NumPy、逆伝播も手書き）一式がある。スライドに載せる数値・観察はすべてここでの実測に基づく（詳細は `doc/course-arc.md`）。
