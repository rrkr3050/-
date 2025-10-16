# SBERTファインチューニング プロジェクト 🧠

## 概要

このプロジェクトは、既存の日本語Sentence-BERT（SBERT）モデルを扱うスクリプト群です。

## プロジェクト構成

```
SBERT_finetuning/
├── train.py                # 👈 モデルの学習と保存を行うスクリプト
├── evaluate.py             # 👈 学習済みモデルの性能を評価するスクリプト
├── config.py               # 👈 各種パスや学習設定を管理するファイル
├── requirements.txt        # 👈 必要なライブラリの一覧
├── README.md               # 👈 (このファイル)
|
└── src/
    └── data_loader.py      # 👈 データ読み込み関連の処理
```