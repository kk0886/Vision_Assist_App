# PC 評価

```powershell
python evaluation/run.py --paving android/app/src/main/assets/a_control.onnx --objects android/app/src/main/assets/objects.onnx --image data/test.jpg --output outputs/test
```

`--gt-mask` は確認済み可視領域の二値マスクを指定します。推論結果を真値としないでください。`--conf` は診断用閾値（Androidの占有判断閾値は.25のまま）。`report.json` は予測枠・占有状態・処理時間、PNGはマスク、JPGは可視化です。固定入力、OS/ハードウェア、モデル、評価分割を揃えて比較します。全物体の枠がない場合、点命中と完全な検出RecallやmAPを混同しないでください。

`results/` は過去の実験から抽出した集計のみです。画像、位置情報、個人名、本機パス、個人の録画は含まれません。再計算には許可済み原データが必要です。

`evaluate_manifest.py --manifest <JSON> --paving <ONNX> --objects <ONNX> --output outputs/metrics.json` はグループ分割をチェックして集計します。マニフェストの各要素は `id`, `image`（相対パス）, `group`, `split`, `tactile_present`（true/false/null）, 任意の `gt_mask`, 任意の `targets`（各 `id`, `point:[x,y]` 正規化座標, `label`, `occupancy`）を含みます。点評価では全枠のPrecision/mAPは算出しません。同じマニフェストでA/B/C3およびD0/D2を別々に実行してください。元の歴史的データの全画像・真値・分割は非同梱です。
