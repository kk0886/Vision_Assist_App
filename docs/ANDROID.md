# Android の導入と検証

1. JDK 17、Android Studio、SDK 35、Gradle 8.11.1 を用意。Windows のプロジェクトパスはASCIIのみとしてください。`local.properties` は Android Studio で生成するか、実環境の SDK パスを設定し Git には追加しません。
2. `models/README.md` に従って A と D0 を assets に配置。`python models/verify_assets.py` で検証。サンプル画像は `examples/make_sample.py` で生成、または利用許可済みの画像を `sample.jpg` として配置。
3. `gradle -p android assembleDebug`（ラッパーなし、Gradle 8.11.1を使用）。Android Studio からも実行可能。APKは `android/app/build/outputs/apk/debug/app-debug.apk`。
4. テスト端末でインストールし、カメラ権限・静止画像・固定サンプル・単／双モデル切替・Mask表示・監査ZIPエクスポートを確認。研究用アプリの表示は安全判定ではありません。

過去の本機構築は 2026-12-01 にASCIIパスに複製して `BUILD SUCCESSFUL`。アプリID `org.tactileresearch.occupancy`、versionCode 2、versionName `1.1-fp-audit-debug`。基準版と同一署名を確認。過去監査版APK SHA256 `0f869f099e6b7161eaaacb89b59970289c9d8f30b509b5199e71ff20eed63524`、155290777 bytes。公開用のソース整理後の再ビルドは別途必要です。APK配布は教員・権利者確認後のGitHub Releases等を想定し、現在公開していません。

API30 x86_64エミュレータの歴史的な双モデル試験は5.9処理FPS、平均157.8ms、P95 181.1ms（模擬カメラ、検出枠のない画面）。実機のsingleモードでは学校とスマホ画面の再撮影を実施。代表表示6.8–8.3FPS、平均122.1–132.1ms、P95 132.2–153.6ms（選択した表示フレームの値、全フレーム統計ではない）。双モデルの実機性能・安定性は未確認です。

監査ZIPには原画像が含まれるため個人情報保護の対象です。端末で明示的に保存し、公開リポジトリにアップロードしないでください。
