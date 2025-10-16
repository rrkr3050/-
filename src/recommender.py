# src/recommender.py

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# --- ベクトル計算 ---

def making_vector_pair(affective_vector, book_vector):
    """感性ベクトルと本の特徴ベクトルを類似度順にペア付けする"""
    similarity_matrix = cosine_similarity(affective_vector, book_vector)
    matched_indices = set()
    result = []
    for i in range(similarity_matrix.shape[0]):
        sim_row = similarity_matrix[i]
        sorted_idx = np.argsort(sim_row)[::-1]
        for idx in sorted_idx:
            if idx not in matched_indices:
                matched_indices.add(idx)
                result.append(book_vector[idx])
                break
    return np.stack(result, axis=0)

def weighted_average_vectors(vectors1, vectors2, beta):
    """二つのベクトル列の加重平均を計算する"""
    assert 0.0 <= beta <= 1.0, "βは0.0から1.0の間である必要があります"
    return (1 - beta) * np.array(vectors1) + beta * np.array(vectors2)

# --- 推薦ロジック ---

def detect_match_books(affective_vector, sorted_book_vectors, threshold1, threshold2, threshold3):
    """類似度に基づき、推薦対象となる本か判定する"""
    # np.einsumで行列の内積を効率的に計算
    
    similarities = np.array([
        cosine_similarity(np.array(affective_vector)[i].reshape(1, -1), np.array(sorted_book_vectors)[i].reshape(1, -1))[0, 0]
        for i in range(np.array(affective_vector).shape[0])
    ])
    
    #similarities = np.einsum('ij,ij->i', affective_vector, sorted_book_vectors)
    
    print("affective_vector :",affective_vector)
    print("sorted_book_vectors :",sorted_book_vectors)
    print("similarities :",similarities)
    
    max_similarity = np.max(similarities)
    
    
    
    sum_over_threshold2 = np.sum(similarities[similarities >= threshold2])
    
    recommend = (max_similarity >= threshold1) or (sum_over_threshold2 >= threshold3)
    
    print("max_similarity >= threshold1 :",max_similarity," : ",threshold1)
    print("sum_over_threshold2 >= threshold3 :",sum_over_threshold2," : ",threshold3)
    print("recommend :",recommend)
    
    return recommend

def recommend_books(affective_vector, all_books_data, t1, t2, t3):
    """推薦対象となる本のインデックスリストを返す"""
    recommend_book_indices = []
    for idx, book_data in enumerate(all_books_data):
        book_vector_set = np.array(book_data['vectors'])
        sorted_vector = making_vector_pair(affective_vector, book_vector_set)
        
        if detect_match_books(affective_vector, sorted_vector, t1, t2, t3):
            recommend_book_indices.append(idx)
            
    return recommend_book_indices

def update_sensitivity(sensitivity, new_reviews, n_reputation, all_books_data):
    """評価に基づき感性ベクトルを更新する"""
    updated_sensitivity = np.array(sensitivity)
    
    for book_idx, rating in new_reviews.items():
        try:
            # book_idxはall_books_dataのインデックス
            target_book = all_books_data[book_idx]
            feature_vectors = np.array(target_book['vectors'])
            
            sorted_feature = making_vector_pair(updated_sensitivity, feature_vectors)
            
            beta = 1.0 if n_reputation == 0 else rating / n_reputation
            beta = min(beta, 1.0) # βが1を超えないように
            
            updated_sensitivity = weighted_average_vectors(updated_sensitivity, sorted_feature, beta)
            print(f"✅ 『{target_book['title']}』の評価を反映しました。")

        except IndexError:
            print(f"⚠️ 無効なインデックス'{book_idx}'のためスキップします。")
        except Exception as e:
            print(f"⚠️ 処理中にエラーが発生しました (インデックス: {book_idx}): {e}")
            
    return updated_sensitivity # list[np.ndarray]の形式に戻して返す