# ReKep の WidowX AI への移植（`robot/widowx-ai` ブランチ）

元の ReKep を Trossen の WidowX AI（シミュレーション、OmniGibson）に移植したもの。論文の実機の設定に近い動かし方（`--rekep_paper`）、キーポイント提案の見直し、確かめ用の場面（カップ・皿・野菜・おもちゃを指定の場所へ運ぶ。下では「クレーンゲーム」と呼ぶ）を足している。

- 元のコード：[huangwl18/ReKep](https://github.com/huangwl18/ReKep)（Wenlong Huang ほか、CoRL 2024）
- 移植の経緯：[docs/widowxai_bringup_status.md](docs/widowxai_bringup_status.md)
- OpenAI のキーは `.env` に置き、コミットしない（`.gitignore` 済み）

## クレーンゲームの動かし方（2026-12-06 時点）

手書きの制約で、カップ・皿・野菜・おもちゃの 4 つの場面を運ぶところまでは確認済み。経緯と結果は
[docs/experiments_2026-12-04.md](docs/experiments_2026-12-04.md)（カップ・皿。最後の 15 回で 13 回成功、失敗 2 回は原因特定済み）と
[docs/scenes_2026-12-06.md](docs/scenes_2026-12-06.md)（大皿の改善、野菜・おもちゃの場面、GPU の異常と CPU への切り替え）。
API で制約を作る経路のキーポイント提案の見直しは
[docs/keypoint_proposal_2026-12-04.md](docs/keypoint_proposal_2026-12-04.md)。

### 共通の設定

設定ファイルの既定値（100 Hz、フィルタなし）は、ペンの場面と共用のため変えていない。
クレーンゲームでは **必ず次の引数を付ける**（以下 `$COMMON`）。

```bash
COMMON="--config ./configs/config_widowxai.yaml --rekep_paper --path_collision_margin 0.05 \
  --set env.og_sim.physics_frequency=200 \
  --set env.filter_grasp_collisions=true --set env.filter_restart_sim=true \
  --set main.grasp_table_clearance=0.003"
```

| 引数 | 意味 |
|---|---|
| `--rekep_paper` | 論文の実機と同じ解き方・動かし方（5 mm / 1° 刻み、今の関節角から IK）。目標の姿勢のソルバも論文に合わせている（下の説明） |
| `physics_frequency=200` | 100 Hz では落とした物体が跳ねる・大皿で落ちることがあった |
| `filter_grasp_collisions` / `filter_restart_sim` | 掴んでいる間は指と物体の衝突を切る（シミュレータの把持補助で指が物体にめり込むことへの補正。実機には無い）。**再起動ありでないと効かない**。再起動の次のステップでは、録画の前に描き直す（しないと初期姿勢の腕が 1 コマ混ざる） |
| `grasp_table_clearance=0.003` | 掴む高さの下限を「机の当たり判定の面＋指先の出っ張り＋3 mm」にする |

- **目標の姿勢のソルバ**：物を運ぶときに手が大きく傾く問題を直すため、2026-12-26 に `--rekep_paper` へ論文（付録 A.8）の 2 点を足した。
  手の届きやすさのコストを「逆運動学の反復回数」から「残差」にし、手の向きの範囲を下向きの半球に限る。変更前に戻すときは
  `--set subgoal_solver.paper.ik_residual_weight=0 --set subgoal_solver.paper.facing_down_bounds=false
  --set subgoal_solver.paper.resume_from_last=false` を付ける。
  この計算は numba で機械語にしている（式は同じで、約 4〜5 倍速い）。Python のままで動かすときは
  `--set subgoal_solver.paper.compiled=false` を付ける。初めて動かすときだけ、変換に数秒かかる。
- 段の途中で目標の姿勢を計算し直すときは、必ずその段の前の答えから始める。以前は、前の答えが制約をわずかに
  （0.0001 超）破ると 1 つ前の段の答えから始まり、運んでいる途中で目標が別の向きの解に切り替わることがあった
  （ペンで 174°。どちらの向きで入れてもよいが、途中で切り替わると腕が振り回される）。
- **通り道のソルバ**も論文に合わせている。手の届きやすさを残差で測り、手の向きの範囲を下向きの半球に限り、
  段の 1 回目の計算を局所探索で仕上げる。変更前に戻すときは `--set path_solver.paper.ik_residual_weight=0
  --set path_solver.paper.facing_down_bounds=false --set path_solver.paper.local_search=false` を付ける。
- 関節の速さの上限（既定ではオフ。論文にはない、実機の安全のための設定）：`--set env.max_joint_speed=0.3` で、
  各関節を URDF の速さの上限の 30% までに抑える。超えそうなときは全部の関節を同じ割合で遅くするので、
  通る姿勢は変わらない。`--rekep_paper` と一緒に使う。
- 1 回 3〜5 分、最大 8 分ほど（`timeout 480` を推奨）。
- 毎回、最後にシミュレータを閉じるところで異常終了する（終了コード 139）。結果の判定の後なので問題ない。
- **途中でシミュレータが `CUDA error 700` で落ちるとき**は、環境変数 `REKEP_GPU_DYNAMICS=0` を付けて物理を CPU で
  計算する（坂本の PC では 12/6 の夕方以降、GPU の実行 11 回中 7 回が落ちた。CPU では 13 回とも落ちていない）。
  既定は元の ReKep と同じ GPU。CPU で結果が変わらないかはカップ 3 回でしか比べていない（2 回成功・1 回失敗。
  [docs/scenes_2026-12-06.md](docs/scenes_2026-12-06.md) §4）。シミュレーション側の補正で、論文・実機とは関係ない。
- `REKEP_TRAJ_LOG=<csv>` を付けると毎ステップの軌跡を記録する。`python tools/audit_traj.py <csv>` で
  暴れ（`VIOLENT`）、押し付け（`PRESS`）、把持中の指と物体の接触（`CONTACT`）を確認できる。
- 成否は最後に `[OUTCOME] SUCCESS / FAILURE` と出る（入れ物の中・置いた・離した・入れ物が動いていない）。

### 手書きの制約で動かす

```bash
python main.py --task cups --use_cached_query --program_dir ./vlm_query/cups_red_cup $COMMON
# 初期位置をずらす: --obj_offset red_cup:+0.015,-0.010
```

カップの場面（`--task cups`）の 4 物体：

| 物体 | 手書きの制約 | 指示文 | 判定 |
|---|---|---|---|
| 赤いカップ | `vlm_query/cups_red_cup` | `put the red cup in the box` | `red_cup:box` |
| 青いカップ | `vlm_query/cups_blue_cup` | `put the blue cup in the box` | `blue_cup:box` |
| グラス | `vlm_query/cups_glass` | `put the glass in the box` | `glass:box` |
| マグ | `vlm_query/cups_mug` | `put the mug in the box` | `mug:box` |

ほかの場面（`--task plates` / `basic` / `toys`）も同じ形。手書きの制約は `vlm_query/<場面>_<物体>`、
判定は `<物体>:<入れ物>`、指示文は `put the <物体> in/on the <入れ物>`（各フォルダの `metadata.json` にある）。

| 場面 | 物体 → 入れ物 | つかみ方 | 確認した結果（手書きの制約） |
|---|---|---|---|
| `cups` | 赤いカップ・青いカップ・グラス・マグ → 白い箱 | 縁をつまむ | 上の資料のとおり |
| `plates` | 大皿・白い皿・黒い皿 → トレイ | 縁をつまむ | 大皿 6 回中 6 回成功（暴れ 1 回）、白・黒 各 1 回成功 |
| `basic` | 黄ピーマン・赤ピーマン・リンゴ・レモン → ボウル | 上から | 4 物体とも 1 回ずつ成功（CPU） |
| `toys` | 赤い積み木・黄色い積み木・テニスボール・野球ボール → おもちゃ箱 | 上から | 4 物体とも成功（黄色い積み木は 3 回、CPU） |

`basic` と `toys` は、色だけ違う物と、色は同じで形が違う物を組み合わせてある（例：赤ピーマンと黄ピーマン、
赤ピーマンとリンゴ）。指示の言葉で物体を区別できるかを見るため。

### API（VLM）で制約を作って動かす

キーポイントの提案（シミュレータが要る）と VLM への問い合わせ（1 回だけ・課金）を分けて行う。
問い合わせの結果はフォルダに残るので、同じ制約で何度でも回せる。

```bash
# 1. キーポイントの提案（API は使わない）。projected_img.png が VLM に渡す画像
python tools/propose_keypoints.py --scene_file ./configs/og_scene_file_claw_cups.json \
  --config ./configs/config_widowxai.yaml --out keypoint_proposals/cups
# 2. VLM に問い合わせる（課金。確認を求められる。--model gpt-4o-mini で安く予行演習できる）
python tools/query_vlm.py keypoint_proposals/cups --config ./configs/config_widowxai.yaml \
  --instruction "put the blue cup in the box" --grasp_jaw_radial --outcome blue_cup:box \
  --key-file <リポジトリの外に置いたキーのファイル>
#    → vlm_query/<日時>_put_the_blue_cup_in_the_box/ ができる
# 3. その制約で動かす
python main.py --task cups --use_cached_query --program_dir ./vlm_query/<2 でできたフォルダ> $COMMON
```

- `--grasp_jaw_radial` は、手書きの制約と同じ「縁をつまむ」掴み方にする設定。人がタスクごとに与える
  設定で、VLM の出力ではない。付けないと上から掴む方式になり、手書きとの比較に掴み方の違いが混ざる。
- `--outcome` を付けると、手書きと同じ自動判定が出る。
- 応答の解析に失敗しても、`output_raw.txt` は残る。直したら `--reparse <フォルダ>` で、課金なしで作り直せる。
- VLM の出力を手で直して、手書きの制約として使ってもよい（`stage*_constraints.txt` と `metadata.json`）。
- 1 回でそのまま流すこともできる（API に送る直前までは確認済み）：
  `python main.py --task cups --instruction "put the mug in the box" --outcome mug:box $COMMON`
  （`--use_cached_query` なし。`--task cups` なら縁をつまむ設定は自動で付く）。
- 1 の `projected_img.png` は、問い合わせの前に必ず目で見る。指示に出てくる物体と入れ物に点が付いているか、
  物体から外れた点がないか（`keypoints.json` の `snap_cm` が 2 cm を超える点）を確かめる。

### キーポイント提案の変更点（WidowX 用の設定だけ）

元の ReKep のままだと、カップの場面で 17 個の点のうち 4 個がロボットの腕の上、3 個が何もない机の上に出て、
赤いカップには 1 個しか出なかった。`configs/config_widowxai.yaml` で次のように変えている
（詳細と比較の結果は [docs/keypoint_proposal_2026-12-04.md](docs/keypoint_proposal_2026-12-04.md)）。

| 変更 | 設定 | 理由 |
|---|---|---|
| 領域分けを物体ごとに | `keypoint_proposer.segmentation: instance`、`cam_0` の `seg_instance: true` | 元はカテゴリごとで、赤と青のカップ（どちらも teacup）が 1 領域になっていた。論文の実機は SAM で物体ごとに切り出すので、こちらが近い |
| ロボットを候補から外す | `exclude_robot: true` | 元の Fetch は作業範囲の外にいたが、WidowX は机の上にいる。**シミュレーション側の補正** |
| 机・床・壁・天井を候補から外す | `exclude_segments` | 元の画像では机が画面の半分を超え、大きさで自動的に外れていた。高さで切ると箱の底まで消えるので名前で外す。**シミュレーション側の補正** |
| 近い候補をまとめる距離を 6 cm → 3 cm | `min_dist_bt_keypoints: 0.03` | 6 cm ではカップ（7.9 cm 幅・4.7 cm 高）が 1 点に潰れ、中心を出せなかった。物体の大きさに合わせた値の調整 |
| VLM 用カメラを作業場所に寄せ、480 → 960 画素 | `env.camera.0` | 点が増えても番号札が重ならずに読めるようにするため（点の数そのものはカメラでは変わらない） |
| 同じ点の 2 重描画をやめた | `keypoint_proposal.py` | 元のコードの不具合 |

結果、4 つの場面すべてで各物体に 2〜5 個、どれも物体の表面から 1 cm 以内に点が出る。乱数の種で数は少し変わる。
箱の点は壁と縁に出やすく、底の中央には出にくい。

### カップの API 実験の進め方（案）

4 つのカップそれぞれについて、API で作った制約で箱に入れられるかを調べる。

1. キーポイント提案は 1 回だけ行い、4 つのカップで同じ `keypoint_proposals/cups` を使う（画像と点をそろえるため）。
2. 問い合わせはカップごとに 1 回（指示文・判定は上の表のとおり）。同じ制約で 3 回ほど実行する。
   毎回問い合わせると、失敗が制約のせいか実行のばらつきのせいか区別できなくなる。
3. 記録すること：応答を読み取れたか（`--reparse` が要ったか）、制約が使っている点（掴む点・離す点が正しい物体か、
   箱の中心をどう書いたか）、実行結果（`[OUTCOME]` と箱の中心からのずれ）、`tools/audit_traj.py` の判定、
   失敗の原因（分かったものだけ）。
4. 手書きの制約は 4 つとも成功している（比較の基準）。API の出力を手で直した場合は、どこを直したかも残す。
5. 結果を残す `vlm_query/` のフォルダは、画像が 1 つ約 0.7 MB ある。結論に使うものだけコミットする。

### 新しい場面を足すとき

- 物体は `configs/claw_scenes.yaml` に書き、`tools/make_claw_scene.py` で場面のファイルを作る。
- 物体の名前に `table`・`floor`・`wall`・`ceiling` を含めない（キーポイントの候補から外れる）。
- VLM 用カメラは今の 4 つの場面の配置（物体の端まで含めておよそ x −0.36〜+0.08、y −0.25〜+0.39）が収まるように合わせてある。
  この範囲から大きく外れる配置にするなら、`tools/propose_keypoints.py` の画像で写っているかを確かめる。
  腕の待機位置（x > −0.20、y < −0.13）の上は隠れるので避ける（`configs/claw_scenes.yaml` の注記）。
- 置いたら `tools/sweep_keypoints.py`（課金なし）で、どの物体にも点が付くかを確かめる。
- 上からつかむ物は、狭い向きの幅が 6.6 cm くらいまでにする（指は 8.8 cm まで開く。7.3 cm の球は転がした）。
- 入れ物は低いものにする（高さ 14 cm の箱では、縁の上まで持ち上げる姿勢で腕が暴れ、指が縁に当たった）。

以下は元の ReKep の README。

---

## ReKep: Spatio-Temporal Reasoning of Relational Keypoint Constraints for Robotic Manipulation

#### [[Project Page]](https://rekep-robot.github.io/) [[Paper]](https://rekep-robot.github.io/rekep.pdf) [[Video]](https://youtu.be/2S8YhBdLdww)

[Wenlong Huang](https://wenlong.page)<sup>1</sup>, [Chen Wang](https://www.chenwangjeremy.net/)<sup>1*</sup>, [Yunzhu Li](https://yunzhuli.github.io/)<sup>2*</sup>, [Ruohan Zhang](https://ai.stanford.edu/~zharu/)<sup>1</sup>, [Li Fei-Fei](https://profiles.stanford.edu/fei-fei-li)<sup>1</sup> (\* indicates equal contributions)

<sup>1</sup>Stanford University, <sup>3</sup>Columbia University

<img  src="media/pen-in-holder-disturbances.gif" width="550">

This is the official demo code for [ReKep](https://rekep-robot.github.io/) implemented in [OmniGibson](https://behavior.stanford.edu/omnigibson/index.html). ReKep is a method that uses large vision models and vision-language models in a hierarchical optimization framework to generate closed-loop trajectories for manipulation tasks.

**Note: This codebase currently does not contain the perception pipeline used in our real-world experiments, including keypoint tracking, mask tracking, and SDF reconstruction. Instead, it directly accesses this information from the simulation. If you are interested in deploying the code on a real robot, please refer to [this section](#real-world-deployment) below and the paper [Appendix](https://rekep-robot.github.io/rekep.pdf#page=20.09), where further details are provided.**

## Setup Instructions

Note that this codebase is best run with a display. For running in headless mode, refer to the [instructions in OmniGibson](https://behavior.stanford.edu/omnigibson/getting_started/installation.html).

- Install [OmniGibson](https://behavior.stanford.edu/omnigibson/getting_started/installation.html). This code is tested on [this commit](https://github.com/StanfordVL/OmniGibson/tree/cc0316a0574018a3cb2956fcbff3be75c07cdf0f).

NOTE: If you encounter the warning `We did not find Isaac Sim under ~/.local/share/ov/pkg.` when running `./scripts/setup.sh` for OmniGibson, first ensure that you have installed Isaac Sim. Assuming Isaac Sim is installed in the default directory, then provide the following path `/home/[USERNAME]/.local/share/ov/pkg/isaac-sim-2023.1.1` (replace `[USERNAME]` with your username).

- Install ReKep in the same conda environment:
```Shell
conda activate omnigibson
cd ..
git clone https://github.com/huangwl18/ReKep.git
cd ReKep
pip install -r requirements.txt
```

- Obtain an [OpenAI API](https://openai.com/blog/openai-api) key and set it up as an environment variable:
```Shell
export OPENAI_API_KEY="YOUR_OPENAI_API_KEY"
```

## Running Demo

We provide a demo "pen-in-holder" task that illustrates the core idea in ReKep. Below we provide several options to run the demo.

Notes:
- An additional `--visualize` flag may be added to visualize every solution from optimization, but since the pipeline needs to repeatedly solves optimization problems, the visualization is blocking and needs to be closed every time in order to continue (by pressing "ESC").
- Due to challenges of determinism of the physics simulator, different runs with the same random seed may produce different results. It is possible that the robot may fail at the provided task, especially when external disturbances are applied. In this case, we recommend running the demo again.

### Demo with Cached Query

We recommend starting with the cached VLM query.

```Shell
python main.py --use_cached_query [--visualize]
```

A video will be saved to `./videos` by default.

<img  src="media/pen-in-holder.gif" width="480">

### Demo with External Disturbances

Since ReKep acts as a closed-loop policy, it is robust to disturbances with automatic failure recovery both within stages and across stages. To demonstrate this in simulation, we apply the following disturbances for the "pen-in-holder" task:

- Move the pen when robot is trying to grasp the pen

- Take the pen out of the gripper when robot is trying to reorient the pen

- Move the holder when robot is trying to drop the pen into the holder

<img  src="media/pen-in-holder-disturbances.gif" width="480">

Note that since the disturbances are pre-defined, we recommend running with the cached query.

```Shell
python main.py --use_cached_query --apply_disturbance [--visualize]
```
### Demo with Live Query

The following script can be run to query VLM for a new sequence of ReKep constraints and executes them on the robot:

```Shell
python main.py [--visualize]
```

## Setup New Environments
Leveraging the diverse objects and scenes provided by [BEHAVIOR-1K](https://behavior.stanford.edu/) in [OmniGibson](https://behavior.stanford.edu/omnigibson/index.html), new tasks and scenes can be easily configured. To change the objects, you may check out the available objects as part of the BEHAVIOR assets on this [page](https://behavior.stanford.edu/knowledgebase/objects/index.html) (click on each object instance to view its visualization). After identifying the objects, we recommend making a copy of the JSON scene file `./configs/og_scene_file_pen.json` and edit the `state` and `objects_info` accordingly. Remember that the scene file need to be supplied to the `Main` class at initialization. Additional [scenes](https://behavior.stanford.edu/knowledgebase/scenes/index.html) and [robots](https://behavior.stanford.edu/omnigibson/getting_started/examples.html#robots) provided by BEHAVIOR-1K may also be possible, but they are currently untested.

## Real-World Deployment
To deploy ReKep in the real world, most changes should only be needed inside `environment.py`. Specifically, all of the "exposed functions" need to be changed for the real world environment. The following components need to be implemented:

- **Robot Controller**: Our real-world implementation uses the joint impedance controller from [Deoxys](https://github.com/UT-Austin-RPL/deoxys_control) for our Franka setup. Specifically, when `execute_action` in `environment.py` receives a target end-effector pose, we first calculate IK to obtain the target joint positions and send the command to the low-level controller.
- **Keypoint Tracker**: Keypoints need to be tracked in order to perform closed-loop replanning, and this typically needs to be achieved using RGD-D cameras. Our real-world implementation uses similarity matching of [DINOv2](https://github.com/facebookresearch/dinov2) features calculated from multiple RGB-D cameras to track the keypoints (details may be found in the [paper](https://rekep-robot.github.io/rekep.pdf) appendix). Alternatively, we also recommend trying out specialized point trackers, such as [\[1\]](https://github.com/henry123-boy/SpaTracker), [\[2\]](https://github.com/google-deepmind/tapnet), [\[3\]](https://github.com/facebookresearch/co-tracker), and [\[4\]](https://github.com/aharley/pips2).
- **SDF Reconstruction**: In order to avoid collision with irrelevant objects or the table, an SDF voxel grid of the environment needs to be provided to the solvers. Additionally, the SDF should ignore robot arm and any grasped objects. Our real-world implementation uses [nvblox_torch](https://github.com/NVlabs/nvblox_torch) for ESDF reconstruction, [cuRobo](https://github.com/NVlabs/curobo) for segmenting robot arm, and [Cutie](https://github.com/hkchengrex/Cutie) for object mask tracking.
- **(Optional) Consistency Cost**: If closed-loop replanning is desired, we find it helpful to include a consistency cost in the solver to encourage the new solution to be close to the previous one (more details can be found in the [paper](https://rekep-robot.github.io/rekep.pdf) appendix).
- **(Optional) Grasp Metric or Grasp Detector**: We include a cost that encourages top-down grasp pose in this codebase, in addition to the collision avoidance cost and the ReKep constraint (for identifying grasp keypoint), which collectively identify the 6 DoF grasp pose. Alternatively, other grasp metrics can be included, such as force-closure. Our real-world implementation instead uses grasp detectors [AnyGrasp](https://github.com/graspnet/anygrasp_sdk), which is implemented as a special routine because it is too slow to be used as an optimizable cost.

Since there are several components in the pipeline, running them sequentially in the real world may be too slow. As a result, we recommend running the following compute-intensive components in separate processes in addition to the main process that runs `main.py`: `subgoal_solver`, `path_solver`, `keypoint_tracker`, `sdf_reconstruction`, `mask_tracker`, and `grasp_detector` (if used).

## Known Limitations
- **Prompt Tuning**: Since ReKep relies on VLMs to generate code-based constraints to solve for the behaviors of the robot, it is sensitive to the specific VLM used and the prompts given to the VLM. Although visual prompting is used, typically we find that the prompts do not necessarily need to contain image-text examples or code examples, and pure-text high-level instructions can go a long way with the latest VLM such as `GPT-4o`. As a result, when starting with a new domain and if you observe that the default prompt is failing, we recommend the following steps: 1) pick a few representative tasks in the domain for validation purposes, 2) procedurally update the prompt with high-level text examples and instructions, and 3) test the prompt by checking the text output and return to step 2 if needed.

- **Performance Tuning**: For clarity purpose, the entire pipeline is run sequentially. The latency introduced by the simulator and the solvers gets compounded. If this is a concern, we recommend running compute-intensive components, such as the simulator, the `subgoal_solver`, and the `path_solver`, in separate processes, but concurrency needs to be handled with care. More discussion can be found in the "Real-World Deployment" section. To tune the solver, the `objective` function typically takes the majority of time, and among the different costs, the reachability cost by the IK solver is typically most expensive to compute. Depending on the task, you may reduce `sampling_maxfun` and `maxiter` in `configs/config.yaml` or disable the reachability cost. 

- **Task-Space Planning**: Since the current pipeline performs planning in the task space (i.e., solving for end-effector poses) instead of the joint space, it occasionally may produce actions kinematically challenging for robots to achieve, especially for tasks that require 6 DoF motions.

## Troubleshooting

For issues related to OmniGibson, please raise a issue [here](https://github.com/StanfordVL/OmniGibson/issues). You are also welcome to join the [Discord](https://discord.com/invite/bccR5vGFEx) channel for timely support.

For other issues related to the code in this repo, feel free to raise an issue in this repo and we will try to address it when available.
