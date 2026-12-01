# モデルの配置（非公開の研究成果）

権利・再配布条件の確認が完了するまで、重みと学習データをGitに登録しません。公開されているベースモデルだけでは、今回学習したAを完全に再現できません。研究者から許可済みの方法で以下の実ファイルを受領してください。URLが未発行のため、架空のダウンロードURLは記載しません。

| 役割 | Android配置名 | SHA-256 |
|---|---|---|
| A：通常微調整 | `a_control.onnx` | `266d9190277d8dda4b1c971a4b9f22ef01fa946425e4e57e1696334ae76db8e1` |
| D0：YOLOE-26n 14クラス | `objects.onnx` | `ec40ca420e0f2004aed09cd81650e7a8023d0124a02cbef4abd357abffa74805` |
| C3研究候補（未配備） | 別途保管 | `5c3c5bd0cb2a23fab18b8b59820fc152ae65d4cb1f29dd1f5e243471507f1717` |
| D2研究候補（未配備） | 別途保管 | `1c01955cd13662507bfc97d82f7fdc9a09a5bc61ab7c4362ec01ad39c162d15e` |

基準A/D0を `android/app/src/main/assets/` に配置して、リポジトリのルートで `python models/verify_assets.py` を実行します。`models.json` は基準版の固定マニフェストです。モデル変更時は形状、出力クラス順、ハッシュ、推論と後処理を改めて検証します。

初期モデルは [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) と [YOLOE](https://docs.ultralytics.com/models/yoloe/) の提供元から利用条件を確認して取得してください。C3 の再学習には研究者の A `.pt` と許可済みデータが必要です。
