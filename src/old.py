import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import sqlite3
import os
import config




###vectorize
def making_vector_pair(affective_vector, book_vector):
    """
    感性ベクトルと本の特徴ベクトルを類似度順にペア付けし、
    感性ベクトルの順に並べた本の特徴ベクトルを出力する。

    Parameters:
    - affective_vector: numpy.ndarray of shape (20, D)
    - book_vector: numpy.ndarray of shape (20, D)

    Returns:
    - sorted_book_vectors: numpy.ndarray of shape (20, D)
    """
    # 類似度行列（20x20）
    similarity_matrix = cosine_similarity(affective_vector, book_vector)

    # 感性ベクトルごとに最も類似度が高い book_vector を探す（重複なし）
    matched_indices = set()
    result = []

    for i in range(similarity_matrix.shape[0]):
        # 各感性ベクトルに対して、最も似ている本ベクトルを探す
        sim_row = similarity_matrix[i]
        sorted_idx = np.argsort(sim_row)[::-1]  # 類似度降順

        for idx in sorted_idx:
            if idx not in matched_indices:
                matched_indices.add(idx)
                result.append(book_vector[idx])
                break

    # shape: (20, D) で返す
    sorted_book_vectors = np.stack(result, axis=0)
    return sorted_book_vectors


import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def detect_match_books(affective_vector, sorted_book_vectors, threshold1, threshold2, threshold3):
    """
    感性ベクトルと並べ替えられた本ベクトルの類似度に基づき、
    推薦対象となる本を検出する。

    Parameters:
    - affective_vector: numpy.ndarray of shape (20, D)
    - sorted_book_vectors: numpy.ndarray of shape (20, D)
    - threshold1: float, max-max 類似度の閾値
    - threshold2: float, 類似度がこの値を超えるタグを抽出する下限
    - threshold3: float, 抽出されたタグ類似度の合計がこれ以上なら推薦

    Returns:
    - recommend: bool ← 推薦対象なら True
    - max_similarity: float ← 最大類似度
    - sum_over_threshold2: float ← threshold2 以上の類似度の合計
    """

    # 各対応ペアの類似度（対角的に）
    similarities = np.array([
        cosine_similarity(affective_vector[i].reshape(1, -1), sorted_book_vectors[i].reshape(1, -1))[0, 0]
        for i in range(affective_vector.shape[0])
    ])

    #print(f"similarities: {similarities}")

    max_similarity = np.max(similarities)
    sum_over_threshold2 = np.sum(similarities[similarities >= threshold2])

    print(f"max_similarity: {max_similarity}")
    print(f"sum_over_threshold2: {sum_over_threshold2}")

    recommend = (max_similarity >= threshold1) or (sum_over_threshold2 >= threshold3)

    return recommend, max_similarity, sum_over_threshold2


def load_affective_vector_from_db():
    """
    データベースの'profile'テーブルから感性ベクトルを読み込む。

    Returns:
        list[np.ndarray] | None: 成功した場合はNumPy配列のリスト、失敗した場合はNoneを返す。
    """
    try:
        script_dir = os.path.dirname(__file__)
        db_path = os.path.abspath(os.path.join(script_dir, '..', 'data', 'books_sql', 'books.db'))
    except NameError:
        db_path = os.path.join('data', 'books_sql', 'books.db')

    if not os.path.exists(db_path):
        print(f"❌ データベースファイルが見つかりません: {db_path}")
        return None

    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT sensitivity_vector_json FROM profile WHERE id = 1")
        result = cursor.fetchone()
        conn.close()

        if result and result[0]:
            print("✅ データベースから感性ベクトルを読み込みました。")
            vector_list = json.loads(result[0])
            return [np.array(vec) for vec in vector_list]
        else:
            print("⚠️ データベースに感性ベクトルが見つかりませんでした。")
            return None
            
    except sqlite3.Error as e:
        print(f"❌ 感性ベクトル読み込み中にデータベースエラーが発生しました: {e}")
        return None
    
def load_all_book_vectors_from_db():
    """
    データベースから全ての本の特徴ベクトルを本ごとにまとめて取得する。

    Returns:
        tuple[list, list] | tuple[None, None]: 
            - 1つ目: 本のIDのリスト (ベクトルの順序と対応)
            - 2つ目: 本ごとの特徴ベクトルセットのリスト
            - 失敗した場合は (None, None)
    """
    try:
        script_dir = os.path.dirname(__file__)
        db_path = os.path.abspath(os.path.join(script_dir, '..', 'data', 'books_sql', 'books.db'))
    except NameError:
        db_path = os.path.join('data', 'books_sql', 'books.db')

    if not os.path.exists(db_path):
        print(f"❌ データベースファイルが見つかりません: {db_path}")
        return None, None

    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        # 本IDでソートして、関連するベクトルをすべて取得
        sql_query = """
        SELECT b.id, t.vector_json
        FROM books b
        JOIN book_tags t ON b.id = t.book_id
        ORDER BY b.id;
        """
        cursor.execute(sql_query)
        results = cursor.fetchall()
        conn.close()

        if not results:
            print("⚠️ データベースに書籍ベクトルが見つかりませんでした。")
            return None, None

        # 本IDごとにベクトルをまとめる辞書
        book_vectors_map = {}
        for book_id, vector_json in results:
            if book_id not in book_vectors_map:
                book_vectors_map[book_id] = []
            
            vec = np.array(json.loads(vector_json))
            book_vectors_map[book_id].append(vec)

        # 辞書から順序を保ったリストに変換
        ordered_book_ids = list(book_vectors_map.keys())
        final_book_vectors = [book_vectors_map[book_id] for book_id in ordered_book_ids]

        print(f"✅ データベースから{len(ordered_book_ids)}冊分の書籍ベクトルを読み込みました。")
        return ordered_book_ids, final_book_vectors

    except sqlite3.Error as e:
        print(f"❌ 書籍ベクトル読み込み中にデータベースエラーが発生しました: {e}")
        return None, None

def recommend_books(affective_vector, book_vectors, threshold1, threshold2,threshold3):
    """
    複数の本ベクトルの中から、感性ベクトルにマッチするものを推薦対象として抽出する。

    Parameters:
    - affective_vector: numpy.ndarray of shape (20, D)
    - book_vectors: list of numpy.ndarray of shape (20, D) → 本ごとの特徴ベクトルセット
    - threshold1: float → max-max 類似度の閾値
    - threshold2: float → 合計類似度の閾値

    Returns:
    - recommend_book_index: list of int → 推薦対象の本のインデックス
    """
    recommend_book_index = []

    for idx, book_vector in enumerate(book_vectors):
        sorted_vector = making_vector_pair(affective_vector, book_vector)
        is_recommend, _, _ = detect_match_books(affective_vector, sorted_vector, threshold1, threshold2,threshold3)

        if is_recommend:
            recommend_book_index.append(idx)

    return recommend_book_index



import numpy as np

def weighted_average_vectors(vectors1, vectors2, beta):
    """
    二つのベクトル列の加重平均を計算する。

    Parameters:
    - vectors1: list[np.ndarray] or np.ndarray
        最初のベクトル列（例: 感性ベクトル群）
    - vectors2: list[np.ndarray] or np.ndarray
        二つ目のベクトル列（例: 特徴ベクトル群）
    - beta: float (0.0〜1.0)
        vectors2 の加重割合（1.0に近いほど vectors2 寄り）

    Returns:
    - list[np.ndarray]
        加重平均されたベクトル列
    """
    assert 0.0 <= beta <= 1.0, "β は 0.0 から 1.0 の間である必要があります"

    vectors1 = np.array(vectors1)
    vectors2 = np.array(vectors2)

    # 加重平均計算
    weighted = (1 - beta) * vectors1 + beta * vectors2
    return weighted



import numpy as np
import json
import os
from numpy.linalg import norm


def update_sensitivity(sensitivity, newreviews, n_reputation, booknames):
    """
    感性ベクトルを更新する。
    データベースから書籍の特徴ベクトルを取得して計算を行う。
    """

    # データベースのパスを解決
    # このスクリプトの場所に基づいて相対パスを決定
    try:
        script_dir = os.path.dirname(__file__)
        db_path = os.path.abspath(os.path.join(script_dir, '..', 'data', 'books_sql', 'books.db'))
    except NameError:
        # 対話モードなどで__file__が未定義の場合のフォールバック
        db_path = os.path.join('data', 'books_sql', 'books.db')

    if not os.path.exists(db_path):
        print(f"❌ データベースファイルが見つかりません: {db_path}")
        return sensitivity # DBがない場合は元の感性ベクトルをそのまま返す

    # 処理ループの前に一度だけデータベースに接続する
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    for book_index, rating in newreviews.items():
        try:
            # book_indexを整数に変換し、リストのインデックスとして使用
            idx = int(book_index)
            title = booknames[idx]
        except (ValueError, IndexError) as e:
            print(f"⚠️ 無効なインデックス'{book_index}'が指定されたため、この本の処理をスキップします。エラー: {e}")
            continue

        try:
            # --- データベースからベクトルを取得 ---
            # 1. タイトルを元にbooksテーブルから本のIDを取得
            cursor.execute("SELECT id FROM books WHERE title = ?", (title,))
            book_result = cursor.fetchone()

            if not book_result:
                print(f"⚠️ データベースに書籍が見つかりません: {title}")
                continue
            
            book_id = book_result[0]

            # 2. 本のIDを元にbook_tagsテーブルから関連するベクトルを全て取得
            cursor.execute("SELECT vector_json FROM book_tags WHERE book_id = ?", (book_id,))
            
            # json.loadsで文字列をリストに変換し、リスト全体を生成
            feature_vectors_raw = [json.loads(row[0]) for row in cursor.fetchall()]

            if not feature_vectors_raw:
                print(f"⚠️ 書籍に関連するベクトルデータがありません: {title}")
                continue

            # 特徴ベクトルを np.ndarray に変換
            feature_vectors = [np.array(vec) for vec in feature_vectors_raw]

            # 感性ベクトルと特徴ベクトルのマッチング
            sorted_feature = making_vector_pair(sensitivity, feature_vectors)

            # βの計算（n_reputationが0の場合は1とする）
            beta = 1.0 if n_reputation == 0 else rating / n_reputation

            # 感性ベクトルの更新
            sensitivity = weighted_average_vectors(sensitivity, sorted_feature, beta)

        except Exception as e:
            print(f"⚠️ 処理中に予期せぬエラーが発生しました ({title}): {e}")
            continue
    
    # 全ての処理が終わったら接続を閉じる
    conn.close()
    return sensitivity


import json

def get_book_titles_from_db():
    """
    データベースから全ての本のタイトルを取得し、リストとして返します。

    Returns:
        list: 本のタイトルの文字列リスト。 e.g., ['走れメロス', 'こころ', ...]
        None: データベースファイルが見つからない場合。
    """
    try:
        # このスクリプト(db_utils.py)があるディレクトリを取得 (src/)
        script_dir = os.path.dirname(__file__)
        
        # データベースファイルの相対パスを構築
        db_path = os.path.abspath(os.path.join(script_dir, '..', 'data', 'books_sql', 'books.db'))

        if not os.path.exists(db_path):
            print(f"❌ エラー: データベースファイルが見つかりません: {db_path}")
            return None

        # データベースに接続
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        # booksテーブルからtitleカラムのデータをすべて取得
        cursor.execute("SELECT title FROM books ORDER BY title")
        
        # fetchall()はタプルのリストを返す -> e.g., [('こころ',), ('走れメロス',)]
        # リスト内包表記を使って、これを文字列のリストに変換します。
        titles = [row[0] for row in cursor.fetchall()]

        # 接続を閉じる
        conn.close()
        
        return titles

    except Exception as e:
        print(f"❌ データベース処理中にエラーが発生しました: {e}")
        return None





def review_book(titles, existing_reviews):
    ##評価データreviewsを出力
    reviews = {}

    while True:
        print("\n本屋大賞受賞作品一覧：")
        for i in range(len(titles)):
            index = i + 1
            title = titles[i]
            if index in existing_reviews:
                print(f"{index} : {title}　評価: {existing_reviews[index]}")
            else:
                print(f"{index} : {title}")

        # タイトル番号の入力
        try:
            n = int(input("\n評価したい本の番号を入力してください: "))
            if not (1 <= n <= len(titles)):
                print("⚠️ 入力された番号は範囲外です。1〜22の範囲で入力してください。")
                continue
        except ValueError:
            print("⚠️ 数字を入力してください。")
            continue

        title = titles[n - 1]
        print(f"『{title}』で間違いないですか？")
        d = input("yes or no: ").strip().lower()
        if d != "yes":
            print("再選択します。")
            continue

        # 評価の入力
        try:
            grade = int(input("この本の評価を1〜5で入力してください: "))
            if not (1 <= grade <= 5):
                print("⚠️ 評価は1〜5の範囲で入力してください。")
                continue
        except ValueError:
            print("⚠️ 数字を入力してください。")
            continue

        print(f"『{title}』に評価 {grade} を設定しました。")
        reviews[n] = grade  # ← 辞書に保存

        # 続行確認
        d = input("続けて評価しますか？ yes or no: ").strip().lower()
        if d != "yes":
            print("終了します。")
            break
        

    return reviews  # ← 辞書を返す


try:
    # スクリプトがあるディレクトリから相対パスを構築
    _SCRIPT_DIR = os.path.dirname(__file__)
    DB_PATH = os.path.abspath(os.path.join(_SCRIPT_DIR, '..', 'data', 'books_sql', 'books.db'))
except NameError:
    # 対話モードなどでのフォールバック
    DB_PATH = os.path.join('data', 'books_sql', 'books.db')

def save_ratings(ratings_dict):
    """
    評価の辞書を受け取り、データベースに書き込みます。
    同じ本に対する評価は新しいもので上書きされます。

    Args:
        ratings_dict (dict): {book_id: rating, ...} の形式の辞書。
                             例: {1: 4.5, 15: 3.0}
    """
    if not isinstance(ratings_dict, dict) or not ratings_dict:
        print("⚠️ 評価データが空か、辞書形式ではありません。処理をスキップします。")
        return

    # データベースファイルの存在チェック
    if not os.path.exists(DB_PATH):
        print(f"❌ エラー: データベースファイルが見つかりません: {DB_PATH}")
        return

    conn = None  # finallyブロックで使えるように外で定義
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()

        # profile_idはローカルアプリなので常に1とする
        profile_id = 1
        
        # executemanyで使うためのタプルのリストを作成
        ratings_to_save = []
        for book_id, rating in ratings_dict.items():
            ratings_to_save.append((profile_id, book_id, rating))

        # UPSERT (UPDATE or INSERT) クエリ
        # UNIQUE制約(profile_id, book_id)に抵触した場合、UPDATEが実行される
        sql_upsert = """
        INSERT INTO ratings (profile_id, book_id, rating)
        VALUES (?, ?, ?)
        ON CONFLICT(profile_id, book_id) DO UPDATE SET
            rating = excluded.rating,
            rated_at = CURRENT_TIMESTAMP;
        """
        
        # executemanyでリスト内のデータを一括で処理
        cursor.executemany(sql_upsert, ratings_to_save)
        
        # 変更をコミット
        conn.commit()
        
        print(f"✅ {len(ratings_to_save)}件の評価をデータベースに保存/更新しました。")

    except sqlite3.Error as e:
        print(f"❌ データベースエラーが発生しました: {e}")
    finally:
        if conn:
            conn.close()
            
# if __name__ == '__main__':
#     # 動作確認用のサンプルデータ
#     sample_reviews = {
#         1: 5.0,  # book_id=1 の本に評価5.0
#         3: 3.5,  # book_id=3 の本に評価3.5
#         1: 4.0   # book_id=1 の本の評価を4.0に更新
#     }
    
#     print("--- 評価保存関数のテスト実行 ---")
#     save_ratings(sample_reviews)

def load_sensitivity_from_db():
    """
    データベースの'profile'テーブルから感性ベクトルを読み込む。
    データが存在しない場合は、初期ベクトルを生成して返す。
    """
    try:
        # スクリプトの場所に基づいてDBへのパスを構築
        script_dir = os.path.dirname(__file__)
        db_path = os.path.abspath(os.path.join(script_dir, '..', 'data', 'books_sql', 'books.db'))
    except NameError:
        # 対話モードなどでのフォールバック
        db_path = os.path.join('data', 'books_sql', 'books.db')

    if not os.path.exists(db_path):
        print(f"❌ データベースファイルが見つかりません: {db_path}")
        # DBがない場合、デフォルトの初期ベクトルを返す
        print("⚠️ デフォルトの初期感性ベクトルを生成します。")
        return [np.zeros(768) for _ in range(20)]

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # profileテーブルから感性ベクトルを取得 (id=1は固定)
    cursor.execute("SELECT sensitivity_vector_json FROM profile WHERE id = 1")
    result = cursor.fetchone()
    conn.close()

    # データベースにベクトルが保存されているかチェック
    if result and result[0]:
        print("✅ データベースから感性ベクトルを読み込みました。")
        # JSON文字列をPythonのリストに変換
        vector_list = json.loads(result[0])
        # list[list[float]] から list[np.ndarray] に変換
        sensitivity = [np.array(vec) for vec in vector_list]
    else:
        # DBにデータがない場合 (初回起動時など)
        print("⚠️ データベースに感性ベクトルが保存されていません。")
        print("   デフォルトの初期感性ベクトルを生成します。")
        sensitivity = [np.zeros(768) for _ in range(20)]
        
    return sensitivity


def save_sensitivity_to_db(sensitivity_vector):
    """
    更新された感性ベクトルをデータベースの'profile'テーブルに保存する。

    Args:
        sensitivity_vector (list): NumPy配列のリストとして表現された感性ベクトル。
    """
    try:
        # スクリプトの場所に基づいてDBへのパスを構築
        script_dir = os.path.dirname(__file__)
        db_path = os.path.abspath(os.path.join(script_dir, '..', 'data', 'books_sql', 'books.db'))
    except NameError:
        # 対話モードなどでのフォールバック
        db_path = os.path.join('data', 'books_sql', 'books.db')

    # NumPy配列のリストを、JSON保存可能な「リストのリスト」に変換
    vector_for_json = [arr.tolist() for arr in sensitivity_vector]
    # PythonオブジェクトをJSON形式の文字列に変換
    vector_json_str = json.dumps(vector_for_json)

    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # profileテーブルのid=1のレコードを更新
        sql_update = """
        UPDATE profile
        SET sensitivity_vector_json = ?,
            last_updated_at = CURRENT_TIMESTAMP
        WHERE id = 1;
        """
        cursor.execute(sql_update, (vector_json_str,))
        conn.commit()
        conn.close()
        print("✅ 感性ベクトルをデータベースに更新しました。")

    except sqlite3.Error as e:
        print(f"❌ 感性ベクトルの保存中にデータベースエラーが発生しました: {e}")


# --- Function 2: Save the review data ---
# This is the 'save_ratings' function from our previous discussion,
# renamed to match your context.

def save_reviews_to_db(review_dict):
    """
    評価の辞書を受け取り、'ratings'テーブルに追記保存する。
    同じ本に対する評価も、新しい履歴として追記される。

    Args:
        review_dict (dict): {book_id: rating, ...} 形式の辞書。
    """
    if not isinstance(review_dict, dict) or not review_dict:
        print("⚠️ 評価データが空です。保存をスキップします。")
        return

    try:
        script_dir = os.path.dirname(__file__)
        db_path = os.path.abspath(os.path.join(script_dir, '..', 'data', 'books_sql', 'books.db'))
    except NameError:
        db_path = os.path.join('data', 'books_sql', 'books.db')

    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        ratings_to_save = [(1, book_id, rating) for book_id, rating in review_dict.items()]

        # 常に新しいレコードとしてINSERT(挿入)するシンプルなクエリ
        sql_insert = "INSERT INTO ratings (profile_id, book_id, rating) VALUES (?, ?, ?)"
        
        cursor.executemany(sql_insert, ratings_to_save)
        conn.commit()
        conn.close()
        print(f"✅ {len(ratings_to_save)}件の評価をデータベースに追記しました。")

    except sqlite3.Error as e:
        print(f"❌ 評価の保存中にデータベースエラーが発生しました: {e}")


def get_titles_from_ids(book_ids):
    """
    本のIDリストを受け取り、対応する本のタイトルのリストを返す。

    Args:
        book_ids (list[int]): 本のIDが入ったリスト。例: [1, 5, 3]

    Returns:
        list[str]: 本のタイトルが入ったリスト。
                   IDの順序は維持される。見つからないIDは "Unknown Title" となる。
    """
    # IDリストが空の場合は、空のリストを返して処理を終了
    if not book_ids:
        return []

    try:
        # スクリプトの場所に基づいてDBへのパスを構築
        script_dir = os.path.dirname(__file__)
        db_path = os.path.abspath(os.path.join(script_dir, '..', 'data', 'books_sql', 'books.db'))
    except NameError:
        # 対話モードなどでのフォールバック
        db_path = os.path.join('data', 'books_sql', 'books.db')

    if not os.path.exists(db_path):
        print(f"❌ データベースファイルが見つかりません: {db_path}")
        return ["Database not found"] * len(book_ids)

    # SQLのIN句で使うプレースホルダを作成 (例: "?,?,?")
    placeholders = ','.join(['?'] * len(book_ids))
    sql_query = f"SELECT id, title FROM books WHERE id IN ({placeholders})"

    conn = None
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        cursor.execute(sql_query, book_ids)
        results = cursor.fetchall()

        # 取得した結果を {id: title} の辞書に変換
        title_map = {row[0]: row[1] for row in results}

        # 元のIDリストの順序を維持して、タイトルのリストを作成
        # .get()を使い、万が一IDが見つからない場合はデフォルト値を返す
        ordered_titles = [title_map.get(book_id, f"Unknown Title (ID: {book_id})") for book_id in book_ids]
        
        return ordered_titles

    except sqlite3.Error as e:
        print(f"❌ データベースエラーが発生しました: {e}")
        return ["DB Error"] * len(book_ids)
    finally:
        if conn:
            conn.close()

def main_menu():

    titles = get_book_titles_from_db()

    while True:
        print("\n===== メインメニュー =====")
        print("以下から選択してください")
        print("1 : 本の推薦")
        print("2 : 本の評価")
        print("q : 終了")

        choice = input("選択肢を入力してください: ").strip().lower()

        if choice == "1":
            print("📚 本を推薦します（ここに推薦処理を記述）")
            sence_vector = np.array(load_affective_vector_from_db())
            book_vectors = load_all_book_vectors_from_db()
            recommend_book_id = recommend_books(sence_vector, book_vectors[1], config.THRESHOLD1, config.THRESHOLD2,config.THRESHOLD3)
            titles = get_titles_from_ids(recommend_book_id)
            for title in titles:
                print(title)
            # recommend_books() などの関数をここで呼び出せます

        elif choice == "2":
            print("📖 本を評価します")
            save_path = "/data/reviews.json"
            if os.path.exists(save_path):
                with open(save_path, "r", encoding="utf-8") as f:
                    exist_review = json.load(f)
                    # JSONのキーはstr型なのでintに変換
                    exist_review = {int(k): v for k, v in exist_review.items()}
            else:
                exist_review = {}
            
            #タイトルの取得
            # 評価の取得
            script_dir = os.path.dirname(__file__)
    
            # データベースファイルの相対パスを構築
            db_path = os.path.join(script_dir, '..', 'data', 'books_sql', 'books.db')

            # データベースに接続
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()

            # booksテーブルからtitleカラムのデータをすべて取得
            cursor.execute("SELECT title FROM books")
            
            # fetchall()はタプルのリストを返す (e.g., [('タイトル1',), ('タイトル2',)])
            # -> リスト内包表記で文字列のリストに変換
            titles = [row[0] for row in cursor.fetchall()]

            # 接続を閉じる
            conn.close()
            #タイトルの取得
            review_dict = review_book(titles, exist_review)

            exist_review.update(review_dict)
            reputation = sum(exist_review.values())

            sensitivity = load_sensitivity_from_db()
            sence = update_sensitivity(sensitivity, review_dict, reputation, titles)
            save_sensitivity_to_db(sence)
            save_reviews_to_db(review_dict)

        elif choice == "q":
            print("終了します。")
            break
        else:
            print("⚠️ 無効な入力です。1、2、または q を入力してください。")
