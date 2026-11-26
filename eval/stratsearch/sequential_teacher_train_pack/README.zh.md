# 顺序教师首轮训练包

生产训练入口，不是新的诊断 pilot，也尚未在你的机器上训练。官方 `weights/ironclad.bin` 只做初始化；新教师 DLL 只产标签；学生只用契约公开观测；评估是官方 `play` 贪心、同 seed 对照，search 关闭。

四局 train 标签量很小（若 K 约 21 且收齐，大约几十到 80 条）。本轮只验证能训练并导出学生，不承诺胜率跃迁。8 个 held-out 在线评估 seed 保持独立，不是可发布胜率。

## 预算（独立 3 小时，不沿用已过期 diagnostic）

- 采集 2 小时 10 分（含 canary；不能占用后面预留）
- 训练 15 分，官方 play 评估 25 分，收尾 10 分
- 全局 watchdog 只杀本 run 登记的教师/官方 play 进程组，到总时限会 SIGTERM 驱动；训练和评估也受硬限
- `driver.log` 完整 tee 标准输出/错误；异常也会校验 protected 并记录 cleanup

## 复制、检查、启动（只一次）

```bash
mkdir -p ~/project/sts2ai/eval/stratsearch/sequential_teacher_train_pack
unzip -o /mnt/c/Users/Shi/Downloads/sequential_teacher_train_pack.zip \
  -d ~/project/sts2ai/eval/stratsearch/sequential_teacher_train_pack

cd ~/project/sts2ai
python3 -m unittest eval/stratsearch/sequential_teacher_train_pack/test_sequential_teacher_train.py
python3 -u eval/stratsearch/sequential_teacher_train_pack/run_sequential_teacher_train.py --check
```

`--check` 读取生产 `prepare.inspect_teacher_sources()` 的真实字段（不是 `verify_sources()` 的另一套返回值）。成功应为 `CHECKED_NOT_STARTED`，报告里的 `teacher_source` 三份 DLL 标志为 true，哈希仍是 `785c6f7b…`、`a1d91654…`、`f440a0aa…`。若再失败，拒绝信息会带实际 path / sha256 / expected。通过后再：

```bash
cd ~/project/sts2ai
python3 -u eval/stratsearch/sequential_teacher_train_pack/run_sequential_teacher_train.py --start
```

结果在 `eval/stratsearch/sequential_teacher_train/`（`driver.log`、`labels.json`、`student/student.bin`、`eval_online/summary.json`）。该目录已存在会拒绝覆盖。包不含游戏和官方权重，需本机已有 `gamebin/v0.107.1` 与 `weights/ironclad.bin`。不要覆盖 official/历史 DLL 或权重。
