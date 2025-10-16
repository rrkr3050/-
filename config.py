import os

# プロジェクトのルートディレクトリを基準にDBのパスを構築
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, 'data', 'books_sql', 'books.db')


# 推薦アルゴリズムの閾値
THRESHOLD1 = 0.8
THRESHOLD2 = 1
THRESHOLD3 = 15

# ユーザープロファイルのID (シングルユーザーなので固定)
PROFILE_ID = 1


# プロジェクトのベースとなるフォルダパス
BASE_DIR = 'E:/Users/raku3/OneDrive - Kyushu Institute Of Technolgy/プログラミング/本推薦アプリ'

# SBERTモデルが保存されているパス
MODEL_PATH = f'{BASE_DIR}/SBERT/fine_tuned_sbert_0716'

# データが格納されているフォルダパス
# 元のタグファイル
SOURCE_TAG_FILE = f'{BASE_DIR}/book_tags.json'
# 書籍ごとに分割されたJSONファイルが保存されるフォルダ
BOOK_DATA_FOLDER = f'{BASE_DIR}/data/books'