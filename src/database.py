# src/database.py

import sqlite3
import json
import numpy as np
import config # config.pyをインポート

def _get_db_connection():
    """データベースへの接続を返すヘルパー関数"""
    conn = sqlite3.connect(config.DB_PATH)
    return conn

def load_sensitivity_vector():
    """profileテーブルから感性ベクトルを読み込む。なければ初期値を返す"""
    try:
        conn = _get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT sensitivity_vector_json FROM profile WHERE id = ?",
            (config.PROFILE_ID,)
        )
        result = cursor.fetchone()
        conn.close()

        if result and result[0]:
            print("✅ データベースから感性ベクトルを読み込みました。")
            vector_list = json.loads(result[0])
            return [np.array(vec) for vec in vector_list]
        else:
            print("⚠️ データベースに感性ベクトルが未登録です。初期ベクトルを生成します。")
            return [np.zeros(768) for _ in range(20)] # 768はベクトルの次元数
            
    except sqlite3.Error as e:
        print(f"❌ DBエラー (感性ベクトル読込): {e}")
        return None

def save_sensitivity_vector(sensitivity_vector):
    """更新された感性ベクトルをDBに保存する"""
    vector_json_str = json.dumps([arr.tolist() for arr in sensitivity_vector])
    try:
        conn = _get_db_connection()
        cursor = conn.cursor()
        sql_update = """
        UPDATE profile SET sensitivity_vector_json = ?, last_updated_at = CURRENT_TIMESTAMP
        WHERE id = ?;
        """
        cursor.execute(sql_update, (vector_json_str, config.PROFILE_ID))
        conn.commit()
        conn.close()
        print("✅ 感性ベクトルをデータベースに更新しました。")
    except sqlite3.Error as e:
        print(f"❌ DBエラー (感性ベクトル保存): {e}")

def load_all_books_with_vectors():
    """全ての本のID、タイトル、および特徴ベクトルを取得する"""
    try:
        conn = _get_db_connection()
        cursor = conn.cursor()
        sql_query = """
        SELECT b.id, b.title, t.vector_json
        FROM books b
        JOIN book_tags t ON b.id = t.book_id
        ORDER BY b.id;
        """
        cursor.execute(sql_query)
        results = cursor.fetchall()
        conn.close()

        if not results:
            print("⚠️ データベースに書籍ベクトルが見つかりませんでした。")
            return [], []

        book_vectors_map = {}
        for book_id, title, vector_json in results:
            if book_id not in book_vectors_map:
                book_vectors_map[book_id] = {'title': title, 'vectors': []}
            
            vec = np.array(json.loads(vector_json))
            book_vectors_map[book_id]['vectors'].append(vec)

        # 順序を保ったリストに変換
        ordered_book_data = list(book_vectors_map.values())
        print(f"✅ データベースから{len(ordered_book_data)}冊分の書籍ベクトルを読み込みました。")
        return ordered_book_data

    except sqlite3.Error as e:
        print(f"❌ DBエラー (書籍ベクトル読込): {e}")
        return [], []

def save_reviews(review_dict):
    """評価データをDBに保存/更新する (UPSERT)"""
    if not review_dict:
        return

    ratings_to_save = [
        (config.PROFILE_ID, book_id, rating)
        for book_id, rating in review_dict.items()
    ]

    try:
        conn = _get_db_connection()
        cursor = conn.cursor()
        sql_upsert = """
        INSERT INTO ratings (profile_id, book_id, rating) VALUES (?, ?, ?)
        ON CONFLICT(profile_id, book_id) DO UPDATE SET
            rating = excluded.rating,
            rated_at = CURRENT_TIMESTAMP;
        """
        cursor.executemany(sql_upsert, ratings_to_save)
        conn.commit()
        conn.close()
        print(f"✅ {len(ratings_to_save)}件の評価をデータベースに保存/更新しました。")
    except sqlite3.Error as e:
        print(f"❌ DBエラー (評価保存): {e}")