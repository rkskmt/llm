# Slide prose

Course-specific additions:

- **Do not introduce an established term with 「〜を X と呼ぶ」** (same rule as ai-lectures' `doc/slide-tone-rules.md`). It reads as if the author were naming the thing on the spot. Put the term first and write what it is as a definition (`X：定義`).
   - Write out what 「この」「これ」 points to: 「隣り合う2文字の組を**バイグラム**と呼ぶ」→「**バイグラム**（[bigram]{.en}）：隣り合う2文字の組」. Swapping only the verb and keeping the pronoun (「これが X」) is not a fix.
   - The title of a slide that defines a term is the term itself (`## 過学習（[Overfitting]{.en}）`).
   - 「と呼ぶ」 stays when the question "who calls it that?" has an answer: the subject is written (「scikit-learn は SSE を `inertia_` と呼ぶ」), the sentence states common usage (「と呼ばれる」「と呼ぶことが多い」), the deck picks one of several existing names, or the author declares a way of seeing something (「この距離を、その点の**誤差**と呼ぼう」).
   - Finding candidates by search is fine; decide whether and how to rewrite each sentence from its context. No bulk replacement.
- **Do not write 「○○を××で△△させる」 or 「○○を、××で△△する」** (same rule as ai-lectures). What the sentence wants to say is usually △△ or ××: bring that to the front and write it short. Once it is in front, the comma after 「○○を」 is not needed either. Examples: 「勾配降下法という1つの探し方で、回帰も分類も NN も学習させる」→「回帰と分類と NN を勾配降下法で学習可能」; 「データに合う直線を、勾配降下法で求める」→「勾配降下法でデータに合う直線を求める」.
