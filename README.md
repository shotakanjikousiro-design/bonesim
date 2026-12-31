# BoneSim 部位認識モデルの学習一式

このブランチは、BoneSim（骨透かしカメラ）の部位認識モデル `models/limbnet.onnx` を学習し直すためのものです。アプリ本体は `main` ブランチにあります。

**[Google Colab で開く](https://colab.research.google.com/github/shotakanjikousiro-design/bonesim/blob/training/BoneSim_training.ipynb)**

1. 「ランタイム」→「ランタイムのタイプを変更」で T4 GPU を選ぶ
2. 「すべてのセルを実行」を押す
3. タブを開いたまま、約3時間待つ（1番目のセルで `SAVE_TO_DRIVE` を選ぶと、途中で切れても続きから始められる）
4. ダウンロードされた `limbnet_new.zip` を受け取る

| ファイル | 内容 |
| --- | --- |
| `BoneSim_training.ipynb` | 上の手順をまとめたノートブック |
| `prepare.py` | 公開データをダウンロードし、人物・腕・脚・手・足の切り抜きと正解ラベルを作る |
| `data.py` `render.py` | 切り抜きに回転・拡大・色・ぶれを加え、正解の地図を描く |
| `train.py` | 学習（`SAVE_TO_DRIVE` を選んでおけば、途中で切れても続きから再開） |
| `evaluate.py` | 学習に使っていない写真で、いまのモデルと比べる |
| `export.py` | アプリ用の形式（ONNX、16ビット）に書き出す |
| `limbnet_v1.pt` | いまアプリに入っているモデルの重み（学習の出発点） |
| `synth_*.tar` | アプリの人体モデルから描いた腕・脚の合成画像と正解の座標 |
| `pose_landmarker_full.task` | MediaPipe Pose（かかと・つま先・手の点を補うために使用） |

## 使っているデータと利用条件

- COCO 2017：注釈 CC BY 4.0。写真は Flickr の利用条件に従います
- Open Images V7：注釈 CC BY 4.0（Google LLC）。写真は CC BY 2.0 と表示されているもの
- `synth_*.tar`：BodyParts3D, © The Database Center for Life Science, CC BY-SA 2.1 JP の体表モデルを変形・描画したもの。同じ CC BY-SA 2.1 JP で公開します
- MediaPipe Pose：Apache License 2.0

COCO と Open Images の写真は、このリポジトリには含まれていません。
