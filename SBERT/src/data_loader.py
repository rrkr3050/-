# src/data_loader.py

import json
from sentence_transformers import InputExample

def load_training_examples(file_path: str):
    """
    JSONファイルから学習データを読み込み、InputExampleのリストを返す。
    
    Args:
        file_path (str): 学習データのJSONファイルへのパス。
        
    Returns:
        list[InputExample]: sentence-transformers用の学習データリスト。
    """
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        return [InputExample(texts=item["texts"], label=float(item["label"])) for item in data]
    
    except FileNotFoundError:
        print(f"エラー: 学習ファイルが見つかりません: {file_path}")
        return []
    except Exception as e:
        print(f"エラー: ファイル読み込み中に問題が発生しました: {e}")
        return []