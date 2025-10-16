# config.py

# ==================================
#  パス設定
# ==================================
# Google Driveのベースパス（環境に合わせて変更）
BASE_DIR = 'E:/Users/raku3/OneDrive - Kyushu Institute Of Technolgy/プログラミング/本推薦アプリ'

# 学習データ
TRAIN_DATA_PATH = f'{BASE_DIR}/traindata/train1.json'

# モデル関連
BASE_MODEL = "sonoisa/sentence-bert-base-ja-mean-tokens"

FINETUNED_MODEL_SAVE_PATH = f'{BASE_DIR}/SBERT/fine_tuned_sbert_0716'

# 評価結果のベクトル保存先
VECTOR_SAVE_DIR = f'{BASE_DIR}/SBERT/vectors'

# ==================================
#  学習ハイパーパラメータ
# ==================================
EPOCHS = 3
BATCH_SIZE = 4
WARMUP_STEPS = 10