# 学習の再現

元データ配布元の条件に従い、YOLOセグメンテーション形式の `data.yaml` を用意します。盲道が明確に存在しない画像のみ空ラベル。実際の盲道画像は可視領域のポリゴンが必要です。近接フレーム・同じ地点グループを別 split に入れないでください。元のA/C3条件は `c3_config.json`（C3: 3 epoch、416、batch8、AdamW、lr .0002、seed42、freeze10）。A/Bは416、10 epoch、batch8、AdamW、lr .001、seed42。Bのみ陰影強調を追加した比較です。元A/Bの厳密再現には、研究者が管理する元の陰影変換・分割マニフェストが必要です。

```powershell
pip install -r requirements.txt
pip install -r training/requirements.txt
python training/train.py --weights models/local/A.pt --data data/reviewed/data.yaml --output runs/c3_new --device 0
```

現在のスクリプトは確認済みのデータを入力とする移植版です。元の研究固有の絶対パスや非公開写真は含まれません。予備実験では859正例＋35負例（各3回、105背景抽出）を使用し、508件の既存開発データで評価しました。公開用スクリプトは勝手に負例を生成せず、分割と許可の確認が前提です。D3 障害物の微調整は未実施です。

`prepare_dataset.py --manifest <確認済みCSV> --output data/reviewed` は `dataset_manifest_template.csv` に従い、グループ跨ぎとバイト重複を拒否し、明示した負例のみ空ラベル化します。視覚近重複の人手確認は事前に必要です。D2 の23語彙は `export_d2.py --base <YOLOE-26n-seg.pt> --text-encoder <対応するMobileCLIP TorchScript> --output runs/d2` で実験的に再生成できます。いずれも許可済みの入力を指定してください。
