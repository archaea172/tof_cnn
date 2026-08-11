# MuJoCo Multi-zone ToF Box Pursuit

8 × 8マルチゾーンToFだけを使い、差動二輪ロボットが移動する箱を追従する
教師あり学習パイプラインです。MuJoCo内の箱の真値からPure Pursuit教師を生成し、
同時刻のToF 4フレームと並進・角速度 `(v, ω)` を対応付けます。

含まれる機能:

- VL53L5CX相当の8 × 8レイキャスト、距離ノイズ、欠損
- 10 Hz差動二輪運動学と滑らかなランダム箱軌道
- 目標距離0.30 mのPure Pursuit教師
- エピソード単位のtrain/validation/test分割
- PyTorch CNNの学習、best/last checkpoint
- STM32N6 Neural-ART向けONNX・INT8 QDQ出力
- Pure PursuitとCNNのMuJoCo閉ループ比較、JSON指標、グラフ

## コードの詳しい解説

処理全体のつながり、座標系、数式、各ファイルのコードを行番号に沿って説明した
日本語ドキュメントは[`CODE_WALKTHROUGH_JA.md`](CODE_WALKTHROUGH_JA.md)です。
「MuJoCoで1サンプルが作られてからSTM32N6向けONNXになるまで」を順番に追えます。

## セットアップ

Python 3.12と`uv`を使用します。

```bash
uv sync
uv run pytest
```

Linuxのテストではheadless EGLを自動設定します。画面表示にはWSLg、X11、Wayland
のいずれかが必要です。利用できない場合、デモはWebAggで
`http://127.0.0.1:8988` に表示されます。

## 一連の実行

既定値は200エピソード × 30秒、30 epoch、評価30エピソードです。

```bash
uv run python generate_dataset.py
uv run python train_model.py
uv run python evaluate_model.py
```

生成物は`artifacts/`以下へ保存されます。

```text
artifacts/
├── dataset/
│   ├── manifest.json
│   ├── train/episode_*.npz
│   ├── validation/episode_*.npz
│   └── test/episode_*.npz
├── model/
│   ├── best.pt
│   ├── last.pt
│   ├── training_metrics.json
│   └── onnx/
│       ├── controller_float.onnx
│       ├── controller_n6_float.onnx
│       ├── controller_n6_int8_qdq.onnx
│       ├── onnx_manifest.json
│       └── onnx_validation.json
└── evaluation/
    ├── evaluation.json
    └── comparison.png
```

短い動作確認は次のように実行できます。

```bash
uv run python generate_dataset.py --output /tmp/tof-data --episodes 6 --seconds 3
uv run python train_model.py --dataset /tmp/tof-data --output /tmp/tof-model --epochs 2
uv run python evaluate_model.py --checkpoint /tmp/tof-model/best.pt \
  --output /tmp/tof-eval --episodes 3
```

全設定をJSONから渡す場合は、`pipeline_config.example.json`をコピーして変更し、
各コマンドへ同じファイルを指定します。明示したコマンドライン引数はJSON値を
上書きします。

```bash
uv run python generate_dataset.py --config pipeline_config.example.json
uv run python train_model.py --config pipeline_config.example.json
uv run python evaluate_model.py --config pipeline_config.example.json
uv run python export_onnx.py --config pipeline_config.example.json
```

`train_model.py`は既定でbest checkpointのONNX変換まで実行します。既存checkpointを
再変換する場合だけ`export_onnx.py`を使用してください。

## 可視化

Pure Pursuit教師で追従するデモ:

```bash
uv run python main.py
```

学習済みCNNで追従するデモ:

```bash
uv run python main.py --checkpoint artifacts/model/best.pt
```

## データ形式

各NPZには以下を保存します。

- `tof`: `(N, 4, 8, 8)`、メートル、未命中は`NaN`
- `valid`: ToFと同形状の有効マスク
- `command`: `(N, 2)`の`[v, ω]`、単位はm/sとrad/s
- `time`: MuJoCo時刻
- `robot_pose`, `box_pose`: ワールド座標の`[x, y, yaw]`
- `target_relative`: センサ座標の箱中心`[x, y]`
- `surface_distance`: センサ原点から箱表面までの距離

床とロボット自身はToFの測距対象から除外します。収集時は車輪指令へ小さな外乱を
加えて回復状態を作りますが、保存する教師ラベルは外乱前のPure Pursuit指令です。
箱が近づいて0.30 mを下回った場合は、距離を戻すため最大0.20 m/sで後退します。

## モデル

CNN入力は距離4チャネルと有効マスク4チャネルです。距離の`NaN`を4.0 mで補完して
正規化し、マスクにより未命中と実距離を区別します。出力は正規化した`(v, ω)`で、
推論時に`-0.20〜0.40 m/s`、`±1.5 rad/s`へ制限します。全ゾーン未検出時は
ネットワークを使用せず即時停止し、1秒継続すると評価エピソードを終了します。

## STM32N6向けONNX

独立した変換コマンド:

```bash
uv run python export_onnx.py \
  --checkpoint artifacts/model/best.pt \
  --dataset artifacts/dataset \
  --output artifacts/model/onnx
```

変換ではopset 13、固定batch=1、QDQ、QInt8、per-channel、MinMax校正を使用します。
校正はtrain splitからseed固定で512サンプルを選び、検証はtest split全体と
30エピソードのMuJoCo閉ループで行います。

出力モデルの役割:

- `controller_float.onnx`: `tof`と`valid`の2入力から物理単位`[v, ω]`を返すPC参照用
- `controller_n6_float.onnx`: 前処理済み単一8ch入力から正規化指令を返す変換元
- `controller_n6_int8_qdq.onnx`: STM32N6 Neural-ARTへ渡す静的INT8 QDQモデル

STM32側では、4枚のToFを古い順に並べます。有効距離は
`clamp(distance_m, 0, 4) / 4`、欠損距離は`1.0`、続く4チャネルのmaskは
有効`1.0`・欠損`0.0`です。入力shapeはNCHWの`(1,8,8,8)`です。出力に対して
`v=clip(y[0]×0.4,-0.2,0.4)`、`ω=clip(y[1]×1.5,-1.5,1.5)`を適用します。
全64ゾーンが欠損した場合はNPUを呼ばず`(0,0)`を指令します。完全な契約とhashは
`onnx_manifest.json`へ保存されます。また最小有効距離が0.20 m未満では、箱がFoVを
覆って横方向が観測不能になるため、NPUを呼ばず`(-0.20 m/s, 0 rad/s)`で緊急後退
します。

[ST Edge AI Core](https://stedgeai-dc.st.com/assets/embedded-docs/quantization.html)
を導入した環境では解析を追加実行できます。

```bash
uv run python export_onnx.py --stedgeai-analyze \
  --stedgeai-profile '<Neural-ART profile>'
```

またはSTツールを直接使用します。

```bash
stedgeai analyze -m artifacts/model/onnx/controller_n6_int8_qdq.onnx \
  --target stm32n6
stedgeai generate -m artifacts/model/onnx/controller_n6_int8_qdq.onnx \
  --target stm32n6 --st-neural-art '<Neural-ART profile>'
```

ボード用profile、メモリ配置、生成CコードのビルドはST Edge AI工程で指定します。
[STM32N6公式手順](https://stedgeai-dc.st.com/assets/embedded-docs/stneuralart_getting_started.html)
も参照してください。

## 現在の範囲

初版は箱と床だけのシーンです。障害物、複数対象、反射率、外乱光、クロストーク、
複数ターゲット応答は扱いません。実機移行時は`SimulationConfig`の車輪寸法、速度、
ToF周期と、`ToFConfig`のノイズ・測距範囲を実測値へ合わせてください。
