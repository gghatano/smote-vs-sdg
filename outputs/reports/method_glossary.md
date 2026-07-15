# 手法の解説

本実験で比較する各データ拡張／合成生成手法について、**概要・仕組み・長所・注意点・参考URL**をまとめる。
実装は `src/cad_synth/samplers.py`（無拡張・SMOTE 系）と `src/cad_synth/synthesizers.py`（SDV 合成生成）にある。
いずれも**各 training fold 内でのみ** fit し、少数クラスを目標比率（`sampling_ratio`）まで拡張する。

> 記法: 「少数クラス」= 本データでは `Normal`（正例）。SMOTE 系の近傍数 `k` は、少数クラスのサンプル数が少ない fold では自動的に縮小される（`k = min(5, n_minority − 1)`）。

---

## 無拡張・ベースライン

### none（無拡張）

- **概要**: リサンプリングを一切行わず、元の不均衡データでそのまま学習するベースライン。
- **仕組み**: 恒等変換（`X, y` をそのまま返す）。他手法が「無拡張に対して本当に改善するのか」を測る基準線。
- **長所**: バイアスや記憶（メモライゼーション）リスクがなく、最も安全。データが元々分離可能なら十分競争力がある。
- **注意点**: 少数クラスの再現率が低くなりやすい。分類器の閾値調整と併用するのが実務的。
- **参考**: [imbalanced-learn: 不均衡データの概説](https://imbalanced-learn.org/stable/introduction.html)

### class_weight_balanced（クラス重み調整）

- **概要**: データは拡張せず、**分類器側**でクラスの重みを不均衡比に応じて調整する（`class_weight='balanced'`）。
- **仕組み**: 損失関数において少数クラスの誤分類ペナルティを `n_samples / (n_classes × n_class)` で重み付け。本実装では拡張器は恒等で、ランナーが分類器に `class_weight='balanced'` を設定する。
- **長所**: 合成行を作らないため記憶リスクゼロ。実装が単純で計算コストも低い。
- **注意点**: 重みに対応した分類器（ロジスティック回帰・RF・SVM 等）でのみ有効。確率校正が崩れることがある。
- **参考**: [scikit-learn: class_weight（用語集）](https://scikit-learn.org/stable/glossary.html#term-class_weight)

---

## SMOTE 系（オーバーサンプリング）

いずれも少数クラスのサンプル空間を補間・複製して増やす手法。混在型データでは、素の SMOTE がカテゴリ/二値列を小数に補間してしまうため、型の扱いが重要（`smotenc` 参照）。本実装ではカテゴリ列を整数エンコードして処理し、生成後に最近傍カテゴリへ復元する。

### random_oversampling（ランダムオーバーサンプリング）

- **概要**: 少数クラスの既存サンプルを**復元抽出で単純複製**して数を揃える。
- **仕組み**: 新しい点は作らず、既存の少数クラス行をランダムに重複させる（`RandomOverSampler`）。
- **長所**: 型を問わず安全（実在する行のみ）。高速で、SMOTE 系の下限ベースラインとして有用。
- **注意点**: 完全な重複を増やすため、過学習を招きやすい。多様性は増えない。
- **参考**: [imbalanced-learn: RandomOverSampler](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.RandomOverSampler.html)

### smote（SMOTE）

- **概要**: 少数クラスの各点と、その `k` 近傍の少数クラス点との間を**線形補間**して合成点を作る（Chawla ら, 2002）。
- **仕組み**: 少数点 `x` と近傍 `x_nn` に対し `x_new = x + λ(x_nn − x)`（`λ∈[0,1]`）。特徴空間はユークリッド距離を仮定。
- **長所**: 単純複製より多様性が高く、決定境界を滑らかにする。不均衡学習の事実上の標準。
- **注意点**: 連続特徴量を前提とするため、カテゴリ/二値列には不適（小数を生成）。外れ値やクラス重複領域にノイズを生みやすい。
- **参考**: [Chawla ら (2002) JAIR](https://doi.org/10.1613/jair.953) ・ [imbalanced-learn: SMOTE](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTE.html)

### smotenc（SMOTE-NC）

- **概要**: **数値とカテゴリが混在**するデータ向けの SMOTE（SMOTE for Nominal and Continuous）。
- **仕組み**: 距離計算でカテゴリ列を特別扱いし、合成点のカテゴリ値は近傍間の**最頻値**で決める（連続列のみ補間）。本実装ではカテゴリ列インデックスを `categorical_features` に渡す（カテゴリ列が無い fold では素の SMOTE にフォールバック）。
- **長所**: 二値フラグやカテゴリを {0,1}/実在カテゴリに保てる。混在型データで最も「安全な実質改善」になりやすい。
- **注意点**: カテゴリ列の型宣言が必須。高カーディナリティのカテゴリでは効果が薄れる。
- **参考**: [imbalanced-learn: SMOTENC](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTENC.html) ・ [Chawla ら (2002) §6.1](https://doi.org/10.1613/jair.953)

### borderline_smote（Borderline-SMOTE）

- **概要**: **決定境界付近**の少数クラス点に絞って合成する SMOTE 変種（Han ら, 2005）。
- **仕組み**: 各少数点の近傍における多数クラス比率から「境界（danger）」点を特定し、その点のみを補間対象にする（本実装は `m_neighbors` で危険度を判定）。
- **長所**: 分類が難しい境界領域を重点的に補強するため、境界付近の判別が改善しうる。
- **注意点**: 境界がノイズを含む場合、逆にノイズを増幅する。安全領域内の少数構造は補強されない。
- **参考**: [Han, Wang, Mao (2005)](https://doi.org/10.1007/11538059_91) ・ [imbalanced-learn: BorderlineSMOTE](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.BorderlineSMOTE.html)

### svm_smote（SVM-SMOTE）

- **概要**: SVM の**サポートベクター**を使って境界付近の少数点を選び、そこから合成する SMOTE 変種（Nguyen ら, 2011）。
- **仕組み**: SVM を学習し、少数クラスのサポートベクター近傍で補間/外挿して合成点を生成する。
- **長所**: SVM が捉えた決定境界に沿って合成するため、Borderline-SMOTE と同様に境界を重点補強できる。
- **注意点**: SVM の学習コストが加わる。少数サンプルが極端に少ないとサポートベクターが不安定。
- **参考**: [Nguyen, Cooper, Kamei (2011)](https://doi.org/10.1504/IJKESDP.2011.039875) ・ [imbalanced-learn: SVMSMOTE](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SVMSMOTE.html)

### adasyn（ADASYN）

- **概要**: 学習が難しい少数点ほど**多く**合成する適応的オーバーサンプリング（He ら, 2008）。
- **仕組み**: 各少数点の近傍に含まれる多数クラス比率に比例して、生成数を配分する。密度分布を適応的に補正。
- **長所**: 判別が難しい領域を自動的に厚くする。境界の学習を助ける。
- **注意点**: 外れ値やノイズ点を「難しい」とみなして過剰生成することがある。生成数がデータ依存で変動する。
- **参考**: [He, Bai, Garcia, Li (2008) IJCNN](https://doi.org/10.1109/IJCNN.2008.4633969) ・ [imbalanced-learn: ADASYN](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.ADASYN.html)

### smote_tomek（SMOTE + Tomek links）

- **概要**: SMOTE で過剰サンプリングした後、**Tomek リンク**でクラス境界の重複点を除去するハイブリッド（Batista ら, 2004）。
- **仕組み**: SMOTE 生成 → 互いに最近傍でクラスが異なるペア（Tomek link）を検出し、その多数側（または両方）を削除して境界を明確化。
- **長所**: SMOTE の多様性に加え、境界のクリーニングでノイズを低減できる。
- **注意点**: クリーニングで有用な境界サンプルも消えることがある。計算量が増える。
- **参考**: [Batista, Prati, Monard (2004) SIGKDD Explorations](https://doi.org/10.1145/1007730.1007735) ・ [imbalanced-learn: SMOTETomek](https://imbalanced-learn.org/stable/references/generated/imblearn.combine.SMOTETomek.html)

### smote_enn（SMOTE + ENN）

- **概要**: SMOTE の後、**Edited Nearest Neighbours（ENN）**でより積極的に誤分類近傍を除去するハイブリッド（Batista ら, 2004）。
- **仕組み**: SMOTE 生成 → 各点について近傍多数決と一致しない点を削除。Tomek より強いクリーニング。
- **長所**: 境界のノイズ除去が強力で、クラス重複が大きいデータで有効なことがある。
- **注意点**: 削除が過剰になり、少数クラスの正例まで消える場合がある。データが小さいと不安定。
- **参考**: [Batista, Prati, Monard (2004) SIGKDD Explorations](https://doi.org/10.1145/1007730.1007735) ・ [imbalanced-learn: SMOTEENN](https://imbalanced-learn.org/stable/references/generated/imblearn.combine.SMOTEENN.html)

---

## 合成データ生成（SDV）

`X_train + y_train` の**同時分布**を生成モデルで学習し、少数クラスの行を条件付き/棄却サンプリングで生成する。SMOTE 系の局所補間と異なり、データ全体の分布・相関を学習する点が特徴。本実装では fold ごとに1回学習し、複数モデル間で再利用する。

### gaussian_copula（Gaussian Copula）

- **概要**: 各列の周辺分布と、列間の相関構造（コピュラ）を分離して学習する**統計的**生成モデル。
- **仕組み**: 各特徴量を周辺分布で正規空間に変換し、多変量正規コピュラで相関を表現してサンプリング（Sklar の定理）。深層学習を用いない軽量モデル。
- **長所**: 小規模データでも安定。学習が高速で、重複を作りにくく、プライバシー代理指標（DCR）が高くなりやすい（=最も「正直」）。
- **注意点**: 線形相関中心のため、複雑な非線形依存や多峰性は捉えにくい。
- **参考**: [SDV: GaussianCopulaSynthesizer](https://docs.sdv.dev/sdv/single-table-data/modeling/synthesizers/gaussiancopulasynthesizer)

### ctgan（CTGAN）

- **概要**: 表形式データ向けの**条件付き GAN**（Xu ら, 2019）。
- **仕組み**: mode-specific normalization で連続列の多峰性を扱い、training-by-sampling でカテゴリの不均衡に対処。生成器と識別器を敵対的に学習（本実装 `epochs=150`, `batch_size=60`）。
- **長所**: 非線形な特徴量依存や複雑な分布を表現できる可能性がある。
- **注意点**: **データ量を要求する**。n が小さいと学習が不安定でモード崩壊しやすく、本実験（n=303）では最下位になった。
- **参考**: [Xu ら (2019) NeurIPS "Modeling Tabular Data using Conditional GAN"](https://arxiv.org/abs/1907.00503) ・ [SDV: CTGANSynthesizer](https://docs.sdv.dev/sdv/single-table-data/modeling/synthesizers/ctgansynthesizer)

### tvae（TVAE）

- **概要**: 表形式データ向けの**変分オートエンコーダ（VAE）**（Xu ら, 2019、CTGAN と同論文）。
- **仕組み**: エンコーダ/デコーダで潜在変数を学習し、潜在空間からサンプリングして生成（本実装 `epochs=150`, `batch_size=60`）。
- **長所**: GAN より学習が安定しやすく、忠実度・有用性ともに高くなりやすい。本実験では PR-AUC 最良。
- **注意点**: 小規模データでは**実レコードを「記憶」しやすい**。本実験では合成行の DCR が最小・カテゴリ準重複が多く、見かけの利得が記憶で水増しされている可能性がある（結果タブ参照）。
- **参考**: [Xu ら (2019) NeurIPS "Modeling Tabular Data using Conditional GAN"](https://arxiv.org/abs/1907.00503) ・ [SDV: TVAESynthesizer](https://docs.sdv.dev/sdv/single-table-data/modeling/synthesizers/tvaesynthesizer)
