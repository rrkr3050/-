import sqlite3
import os

def remove_unique_constraint_from_ratings():
    """
    ratingsテーブルのUNIQUE(profile_id, book_id)制約を解除するマイグレーションスクリプト。
    """
    try:
        script_dir = os.path.dirname(__file__)
        db_path = os.path.join(script_dir, 'books.db')
        print(f"データベース '{db_path}' のマイグレーションを開始します。")

        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        # SQLiteでは直接制約を削除できないため、以下の手順でテーブルを再構築する
        # 1. 既存のテーブル名を変更
        # 2. 新しいスキーマでテーブルを再作成
        # 3. 古いテーブルから新しいテーブルにデータをコピー
        # 4. 古いテーブルを削除
        migration_script = """
        PRAGMA foreign_keys=off;
        BEGIN TRANSACTION;
        ALTER TABLE ratings RENAME TO ratings_old;

        CREATE TABLE ratings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id INTEGER NOT NULL,
            book_id INTEGER NOT NULL,
            rating REAL NOT NULL,
            rated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (profile_id) REFERENCES profile(id),
            FOREIGN KEY (book_id) REFERENCES books(id) ON DELETE CASCADE
        );

        INSERT INTO ratings (id, profile_id, book_id, rating, rated_at)
        SELECT id, profile_id, book_id, rating, rated_at
        FROM ratings_old;
        
        DROP TABLE ratings_old;
        COMMIT;
        PRAGMA foreign_keys=on;
        """

        cursor.executescript(migration_script)
        conn.commit()
        conn.close()
        
        print("✅ マイグレーションが正常に完了しました。")
        print("   'ratings'テーブルのUNIQUE制約が解除され、評価を追記できるようになりました。")

    except sqlite3.Error as e:
        print(f"❌ データベースエラーが発生しました: {e}")

if __name__ == '__main__':
    remove_unique_constraint_from_ratings()