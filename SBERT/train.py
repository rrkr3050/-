# train.py

import os
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, losses

# 自作モジュールと設定ファイルをインポート
import config
from src.data_loader import load_training_examples

def main():
    """
    SBERTモデルのファインチューニングを行い、指定されたパスに保存する。
    """
    # Weights & Biasesのロギングを無効化
    os.environ["WANDB_DISABLED"] = "true"

    # 1. ベースモデルの読み込み
    print(f"ベースモデルを読み込んでいます: {config.BASE_MODEL}")
    model = SentenceTransformer(config.BASE_MODEL)

    # 2. 学習データの準備
    print(f"学習データを読み込んでいます: {config.TRAIN_DATA_PATH}")
    train_examples = load_training_examples(config.TRAIN_DATA_PATH)
    
    if not train_examples:
        print("学習データがないため、処理を終了します。")
        return

    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=config.BATCH_SIZE)
    train_loss = losses.CosineSimilarityLoss(model)

    # 3. 学習の実行
    print("ファインチューニングを開始します...")
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=config.EPOCHS,
        warmup_steps=config.WARMUP_STEPS,
        show_progress_bar=True
    )
    print("✅ 学習が完了しました。")

    # 4. モデルの保存
    print(f"学習済みモデルを保存します: {config.FINETUNED_MODEL_SAVE_PATH}")
    os.makedirs(config.FINETUNED_MODEL_SAVE_PATH, exist_ok=True)
    model.save(config.FINETUNED_MODEL_SAVE_PATH)
    print("✅ モデルの保存が完了しました。")


if __name__ == "__main__":
    main()