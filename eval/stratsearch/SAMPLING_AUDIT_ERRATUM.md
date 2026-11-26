# 战略搜索采样勘误（2026-11-16）

本轮本机审计证实：开局生成的RoomSet事件/普通怪/精英顺序及共享/玩家RelicGrabBag顺序，不因RunRngSet/PlayerRngSet重掷而变化。

因此必须撤回此前“v2/v3没有偷看隐藏未来”的判断。旧greedy基线有效，旧搜索结果作为原始程序输出保留，但不能作为公平无隐藏信息搜索的提升证据，也不能证明目标A10 50%接近实现。

详见 diagnosis/README.md、latentcheck/、latent_types.txt。当前战略搜索已fail closed，只读审计及search0仍可用。完整条件采样修复未做，不应恢复旧二进制继续刷胜率。
