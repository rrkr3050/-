# evaluate.py

import os
import numpy as np
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

import config

def main():
    """
    ファインチューニング済みモデルを読み込み、様々な評価タスクを実行する。
    """
    # 1. 学習済みモデルの読み込み
    try:
        print(f"学習済みモデルを読み込んでいます: {config.FINETUNED_MODEL_SAVE_PATH}")
        model = SentenceTransformer(config.FINETUNED_MODEL_SAVE_PATH)
    except Exception as e:
        print(f"エラー: モデルの読み込みに失敗しました。パスが正しいか確認してください。: {e}")
        return
        
    # --- 評価タスク1: シンプルなペアの類似度計算 ---
    print("\n--- 評価1: シンプルなペアの類似度 ---")
    test_pairs = [
        ("閉鎖空間での心理戦", "密室で繰り広げられる頭脳戦"),
        ("家族との再会", "宇宙戦争の始まり"),
        ("風景描写が美しかった", "自然の情景が繊細に描かれていた"),
    ]
    for text1, text2 in test_pairs:
        emb1 = model.encode(text1)
        emb2 = model.encode(text2)
        similarity = cos_sim(emb1, emb2).item()
        print(f"  - 『{text1}』 vs 『{text2}』 → 類似度: {similarity:.4f}")

    # --- 評価タスク2: 2つの20個のタグリストからベストマッチを探す ---
    print("\n--- 評価2: 20個のタグリストからベストマッチ検索 ---")
    list1 = ["自分らしさの肯定", "清々しい青春感", "行動力への憧れ", "等身大の主人公", "友情の距離感描写", "ちょっと非日常感", "静かな成長物語", "繊細さと大胆さ", "発言と沈黙の対比", "失敗を許す世界", "関係性の心地よさ", "日常の特別さ実感", "変化を受け入れる力", "周囲とのやさしい繋がり", "読後に膳所へ行きたくなる", "笑える青春エピソード", "期待を裏切る構成", "普遍性と個性の共存", "読者を癒す主人公像", "世界をよくする存在感"]
    list2 = ["静かに染み入る感動", "曖昧な関係の尊さ", "丁寧な心情描写", "涙が込み上げる読後感", "大切な人を思い出す", "言葉にしづらい愛情", "自分らしく生きる勇気", "小さな希望の光", "後悔のない選択を促す", "不器用な優しさの描写", "感情の振れ幅に共感", "当たり前の大切さ再認識", "静かな日常の尊さ", "自己肯定への気づき", "優しさが沁みる物語", "人を想う力の尊さ", "感情を閉じる防御本能", "涙を誘う繊細な描写", "温かくも切ない真実", "愛と孤独が交差する"]

    embeddings1 = model.encode(list1)
    embeddings2 = model.encode(list2)
    similarity_matrix = cos_sim(embeddings1, embeddings2).cpu().numpy()

    used_indices = set()
    matched_pairs = []
    for i in range(len(list1)):
        row = similarity_matrix[i, :]
        for j in np.argsort(row)[::-1]:
            if j not in used_indices:
                matched_pairs.append((list1[i], list2[j], row[j]))
                used_indices.add(j)
                break
    
    # 類似度順にソートしてトップ5を表示
    matched_pairs.sort(key=lambda x: x[2], reverse=True)
    for text1, text2, sim in matched_pairs[:5]:
        print(f"  - {sim:.2f} : \"{text1}\" vs \"{text2}\"")

    # --- 評価タスク3: ベクトルをファイルに保存 ---
    print(f"\n--- 評価3: ベクトルをNumpy形式で保存 ---")
    os.makedirs(config.VECTOR_SAVE_DIR, exist_ok=True)
    
    path1 = os.path.join(config.VECTOR_SAVE_DIR, 'list1_vectors.npy')
    np.save(path1, embeddings1)
    print(f"  - list1のベクトルを保存しました: {path1}")

    path2 = os.path.join(config.VECTOR_SAVE_DIR, 'list2_vectors.npy')
    np.save(path2, embeddings2)
    print(f"  - list2のベクトルを保存しました: {path2}")


if __name__ == "__main__":
    main()