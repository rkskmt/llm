# 参照実装（tools/refimpl/）

- `gpt.py` — 教える対象そのもの（Head/MultiHead/FeedForward/Block/GPT、ReLU・dropoutなし・ヘッドごとLinear）。デッキのクラスとこのファイルは**同一に保つ**
- `gpt_np.py`：`gpt.py` の NumPy 版。各層の `backward` を手で書いたもの。構成と初期値の分布は `gpt.py` と同じ。変更したら `check_grad_np.py`（勾配を数値微分・PyTorch と比べる）を実行する。`bench_np.py` は速度と学習曲線を PyTorch と比べる
- `train_neko.py` — 正準訓練スクリプト。`--iters/--tag` で本番(main)・配布(best)を再現。成果物 → `data/runs/neko/`
- `experiments_chimei.py` / `experiments_rnn.py` / `experiments_scaling.py` / `verify_claims.py` / `verify_embeddings.py` / `make_bungo_test.py` / `bench.py` / `experiments_layernorm.py`：実測ログの再現コード
- `inspect_attention.py` — 訓練済みモデルで attention weight を実測（per-head 統計＋ラベル付きヒートマップ＋BertViz HTML）。`attention_maps()` はデッキからも import して使う
- `export_explorer_data.py` — 自作GPTエクスプローラ用の活性ダンプ（`explorer/data_neko.js` を再生成。ckpt_best を作り直したら必ず再実行）
- attention 可視化は matplotlib で描く attention weight のヒートマップ（スライド内の静止画）＋ **BertViz head_view**（対話的に遊ぶ用、[course-arc.md](../course-arc.md) §実測ログ参照）の2段構え
- BLAS（行列積）のスレッド数は `torch.set_num_threads` では制御できない。1スレッドで測るときは `threadpoolctl.threadpool_limits(1)` で囲むか、`OPENBLAS_NUM_THREADS=1` を付けて起動する
