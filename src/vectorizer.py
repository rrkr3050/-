# src/vectorizer.py

import os
import json
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import config
from . import data_manager

# モデルは一度だけ読み込む
print("SBERTモデルを読み込んでいます...")
model = SentenceTransformer(config.MODEL_PATH)
print("✅ モデルの読み込み完了。")

def encode_missing_tags(tags: list, vectors: list):
    """
    既存のベクトルリストを元に、まだベクトル化されていないタグをエンコードする。
    """
    num_tags = len(tags)
    num_vectors = len(vectors)

    if num_tags <= num_vectors:
        return vectors # 更新不要

    new_tags_to_encode = tags[num_vectors:]
    embeddings = model.encode(new_tags_to_encode) # NumPy配列で返る

    # 新しいベクトルを既存のリストに追加
    updated_vectors = vectors + [emb.tolist() for emb in embeddings]
    return updated_vectors

def vectorize_all_books():
    """フォルダ内のすべての書籍データについて、ベクトルを更新する"""
    folder_path = config.BOOK_DATA_FOLDER
    file_list = [f for f in os.listdir(folder_path) if f.endswith(".json")]
    print(f"{len(file_list)} 個のファイルのベクトルを更新します。")

    for filename in tqdm(file_list, desc="ベクトル化処理中"):
        file_path = os.path.join(folder_path, filename)
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # ベクトルを更新
        updated_vectors = encode_missing_tags(data.get("tags", []), data.get("vectors", []))
        data["vectors"] = updated_vectors

        # ファイルに上書き保存
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    print("✅ すべてのファイルのベクトル更新が完了しました。")