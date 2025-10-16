# src/ui.py

from . import database
from . import recommender
import config

def review_book(all_books_data):
    """ユーザーから本の評価を受け付ける"""
    reviews = {}
    
    # 既存の評価をDBから取得するロジックは、必要ならここに追加
    
    while True:
        print("\n--- 書籍一覧 ---")
        for i, book in enumerate(all_books_data):
            # ユーザーには1から始まる番号を見せる
            print(f"{i + 1} : {book['title']}")

        try:
            n_str = input("\n評価したい本の番号を入力してください (終了は'q'): ")
            if n_str.lower() == 'q':
                break
                
            n = int(n_str)
            if not (1 <= n <= len(all_books_data)):
                print("⚠️ 番号が範囲外です。")
                continue
            
            # 内部処理では0から始まるインデックスに変換
            book_index = n - 1
            title = all_books_data[book_index]['title']
            
            grade_str = input(f"『{title}』の評価を1〜5で入力してください: ")
            grade = int(grade_str)
            if not (1 <= grade <= 5):
                print("⚠️ 評価は1〜5の範囲で入力してください。")
                continue
                
            reviews[book_index] = grade
            print(f"-> 『{title}』に評価 {grade} を設定しました。")

        except ValueError:
            print("⚠️ 数字を入力してください。")
            continue
            
    return reviews

def main_menu():
    """メインメニューを表示し、ユーザーの選択に応じて処理を振り分ける"""
    # アプリケーション起動時に一度だけ本のデータを読み込む
    all_books_data = database.load_all_books_with_vectors()
    if not all_books_data:
        print("書籍データが見つからないため、アプリケーションを終了します。")
        return

    while True:
        print("\n===== メインメニュー =====")
        print("1 : 本の推薦")
        print("2 : 本の評価と感性ベクトルの更新")
        print("q : 終了")
        choice = input("選択肢を入力してください: ").strip().lower()

        if choice == '1':
            print("\n📚 あなたへのおすすめ本を検索中...")
            sensitivity = database.load_sensitivity_vector()
            if sensitivity:
                indices = recommender.recommend_books(
                    sensitivity,
                    all_books_data,
                    config.THRESHOLD1,
                    config.THRESHOLD2,
                    config.THRESHOLD3
                )
                if indices:
                    print("\n--- 推薦図書 ---")
                    for idx in indices:
                        print(f"  - {all_books_data[idx]['title']}")
                else:
                    print("-> 今回の条件に合う本は見つかりませんでした。")

        elif choice == '2':
            print("\n📖 本の評価を開始します。")
            new_reviews = review_book(all_books_data)
            
            if new_reviews:
                # 評価をDBに保存
                # book_indexをbook_idに変換する必要があるが、今回は省略
                # database.save_reviews(converted_reviews) 
                
                # 感性ベクトルを更新
                sensitivity = database.load_sensitivity_vector()
                reputation = sum(new_reviews.values()) # ここは簡易的な計算
                
                updated_sensitivity = recommender.update_sensitivity(
                    sensitivity, new_reviews, reputation, all_books_data
                )
                database.save_sensitivity_vector(updated_sensitivity)
            else:
                print("評価が入力されなかったので、メニューに戻ります。")

        elif choice == 'q':
            print("アプリケーションを終了します。")
            break
        else:
            print("⚠️ 無効な入力です。")