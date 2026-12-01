# データ出典・第三者ライセンス

下記は研究記録およびローカルモデルメタデータで確認した出典です。公開原データや重みは含めません。配布前に各条件を再確認してください。

| 対象 | 出典・条件 | 本リポジトリでの扱い |
|---|---|---|
| TP-Dataset | [GRFB-UNet](https://github.com/Chon2020/GRFB-Unet)、Zhang et al., Expert Systems with Applications 238, 122109 (2024), [DOI](https://doi.org/10.1016/j.eswa.2023.122109)。作者資料に [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) と記録 | 原画像・変換ラベル・学習済み重みは非同梱 |
| Ultralytics YOLO11／YOLOE | [Ultralytics](https://github.com/ultralytics/ultralytics)、ローカルONNXのメタデータはAGPL-3.0を示す | 既存SPDX維持、AGPL本文を同梱。重み非同梱。利用条件及びコード全体のライセンスを教員と確認 |
| Obstacle-Dataset OD | [TW0521](https://github.com/TW0521/Obstacle-Dataset)、複数データ源の混合、個別画像の利用条件未確認 | 候補のみ、公開しない |
| TACO | [TACO](https://github.com/pedropro/TACO)、画像ごとの許可条件が不足 | 候補のみ、公開しない |
| Axonix候補 | 原本・再配布条件不明 | 除外 |
| CameraX | [AndroidX](https://developer.android.com/jetpack/androidx/releases/camera) | Gradle依存、バイナリ非同梱 |
| ONNX Runtime | [Microsoft ONNX Runtime](https://github.com/microsoft/onnxruntime) | Gradle/Python依存、バイナリ非同梱 |
| OpenCV | [OpenCV](https://github.com/opencv/opencv) | Gradle/Python依存、バイナリ非同梱 |
| 本人撮影・第三者写真・録画 | 顔・校内の情報・撮影場所等が含まれうる | 全て非同梱。実写例の公開には個別許可と匿名化が必要 |

AGPL本文: [licenses/AGPL-3.0.txt](licenses/AGPL-3.0.txt)。公開用の合成サンプル生成コードは実写データを使用しません。全体のライセンスは既存の教員リポジトリ条件を確認してから確定します。
