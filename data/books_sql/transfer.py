import sqlite3
import json
import os
import glob

def setup_database():
    """
    データベースファイルとテーブルの初期設定を行う関数
    """
    current_dir = os.path.dirname(__file__)
    db_path = os.path.join(current_dir, 'books.db')
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    sql_script = """
    CREATE TABLE IF NOT EXISTS books (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL UNIQUE,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    CREATE TABLE IF NOT EXISTS book_tags (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        book_id INTEGER NOT NULL,
        tag_name TEXT NOT NULL,
        vector_json TEXT NOT NULL,
        FOREIGN KEY (book_id) REFERENCES books(id) ON DELETE CASCADE
    );
    CREATE INDEX IF NOT EXISTS idx_book_id ON book_tags(book_id);
    """
    cursor.executescript(sql_script)
    conn.commit()
    conn.close()
    print(f"✅ データベース '{db_path}' のセットアップが完了しました。")

def migrate_json_to_sql():
    """
    booksフォルダ内のJSONファイルを読み込み、SQLデータベースにデータを移行する関数
    """
    # このスクリプト(transfer.py)があるディレクトリを取得
    script_dir = os.path.dirname(__file__)
    # データベースのパス
    db_path = os.path.join(script_dir, 'books.db')
    # booksフォルダのパス（親ディレクトリに遡ってからbooksへ）
    books_dir = os.path.abspath(os.path.join(script_dir, '..', 'books'))

    if not os.path.isdir(books_dir):
        print(f"❌ エラー: '{books_dir}' フォルダが見つかりません。")
        return

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # booksフォルダ内のすべての.jsonファイルを取得
    json_files = glob.glob(os.path.join(books_dir, '*.json'))
    
    print(f"Found {len(json_files)} JSON files. Starting migration...")

    for file_path in json_files:
        # ファイル名から本のタイトルを取得 (拡張子 .json を除去)
        book_title = os.path.splitext(os.path.basename(file_path))[0]
        
        print(f"  Processing: {book_title}")

        # 1. booksテーブルに本のタイトルを挿入
        try:
            cursor.execute("INSERT INTO books (title) VALUES (?)", (book_title,))
            # 挿入された本のIDを取得
            book_id = cursor.lastrowid
        except sqlite3.IntegrityError:
            # すでに同じタイトルの本が存在する場合
            print(f"    - Book '{book_title}' already exists. Skipping book insertion.")
            # 既存の本のIDを取得
            cursor.execute("SELECT id FROM books WHERE title = ?", (book_title,))
            result = cursor.fetchone()
            if result:
                book_id = result[0]
                # 関連する古いタグ情報を削除（再挿入のため）
                cursor.execute("DELETE FROM book_tags WHERE book_id = ?", (book_id,))
            else:
                # 念のため（基本的にはこのルートは通らないはず）
                print(f"    - Could not find book_id for '{book_title}'. Skipping tags.")
                continue


        # 2. JSONファイルの中身を読み込み、book_tagsテーブルに挿入
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        tags = data.get('tags', [])
        vectors = data.get('vectors', [])
        
        if not tags or not vectors or len(tags) != len(vectors):
            print(f"    - Warning: Invalid or mismatched tags/vectors data in '{book_title}'.")
            continue

        # 挿入するデータのリストを作成
        tags_to_insert = []
        for tag_name, vector_data in zip(tags, vectors):
            # vector_data (リスト) をJSON文字列に変換
            vector_json_str = json.dumps(vector_data)
            tags_to_insert.append((book_id, tag_name, vector_json_str))
        
        # executemanyで高速に一括挿入
        cursor.executemany(
            "INSERT INTO book_tags (book_id, tag_name, vector_json) VALUES (?, ?, ?)",
            tags_to_insert
        )

    # すべての変更をコミット（保存）
    conn.commit()
    conn.close()
    
    print("✅ 全てのデータの移行が完了しました。")


# このファイルが直接実行された場合にのみ、以下の処理を行う
if __name__ == '__main__':
    # Step 1: データベースとテーブルを準備
    setup_database()
    
    # Step 2: JSONデータをデータベースに移行
    migrate_json_to_sql()