# 顺序教师训练包 v2

扩大独立教师选牌标签。学生只从官方 `weights/ironclad.bin` 初始化，不用首轮 `student.bin`。在线评估用隔离 mixed-play DLL：仅 CardReward 走学生，其余决策走冻结官方策略。搜索关闭。不覆盖 official/历史 DLL、官方权重、STOP、旧报告，以及只读的 `eval/stratsearch/sequential_teacher_train/`。

新输出目录：`eval/stratsearch/sequential_teacher_train_v2/`（已存在则拒绝）。8 个新 train world、16 个独立 held-out seed。n=16 不是可发布胜率，不与首轮 8 种子或 confirm8 合并。首轮离线 3 胜是教师特权，不当在线结论。世界未完成不补终局胜负；标签不足 80 条则拒训。

## 机制

官方 `play` 只接受单个 `--model`，`text` 会话不含编码观测，无法在 Python 里对官方 DLL 做可靠分流。本包在 `--check` 时把 `sim/Engine/SimMain.cs` 的副本打补丁（不改仓库原文件），排除 MultiDecisionTeacher，隔离编译到 `eval/stratsearch/mixed_play_cardreward_v2/Sts2Sim.dll`。官方臂仍用官方 `sim/bin/.../Sts2Sim.dll` + 官方权重；混合臂用隔离 DLL，`--model` 为官方权重，`--card-reward-model` 为学生。

## 预算（独立 7 小时 20 分，不延长已过期时限）

- 采集 5 小时 30 分：2 parent，K≈21 时两局并行约 70 分钟，8 局约 4 波，含 canary 与高 K 缓冲
- 训练 20 分，评估 70 分（16 seed × 2 臂），收尾 20 分
- 各段硬限，采集不能吞掉训练/评估

## 复制、检查、启动（只一次）

```bash
mkdir -p ~/project/sts2ai/eval/stratsearch/sequential_teacher_train_pack_v2
unzip -o /mnt/c/Users/Shi/Downloads/sequential_teacher_train_pack_v2.zip \
  -d ~/project/sts2ai/eval/stratsearch/sequential_teacher_train_pack_v2

cd ~/project/sts2ai
python3 -m unittest eval/stratsearch/sequential_teacher_train_pack_v2/test_sequential_teacher_train.py
python3 -u eval/stratsearch/sequential_teacher_train_pack_v2/run_sequential_teacher_train.py --check
```

`--check` 应打印 `CHECKED_NOT_STARTED`，并完成隔离 mixed-play 编译（不改 official/历史 DLL 哈希：`f440a0aa…` / `a1d91654…` / `785c6f7b…`）。需已有首轮 `eval/stratsearch/sequential_teacher_train/config.json`（只读，用于排除其 canaries+main_worlds+eval_seeds，并排除首轮 8 个评估种子与 diagnostic 四枚）。若缺 sim/shared 源码，`--check` 会列出需拷到 Windows Downloads 再放进 WSL 仓库的最小源码清单；不要拷贝或分发 `gamebin/` 与 `weights/`。通过后再：

```bash
cd ~/project/sts2ai
python3 -u eval/stratsearch/sequential_teacher_train_pack_v2/run_sequential_teacher_train.py --start
```

结果在 `eval/stratsearch/sequential_teacher_train_v2/`。本包不含游戏和官方权重。
