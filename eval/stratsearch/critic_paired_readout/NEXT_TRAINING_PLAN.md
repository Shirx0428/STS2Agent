一个最值得投入的下一步（本段未启动）

建议转官方PPO结构做**等预算双臂、仅切换终局胜利HP辅助标签修复的对照续训**，而非继续在14root val调排序器或原样续训。代码依据：scripts/train.py:50–59中a10_release使用--hp-label-fix0；train/sts2ai/curriculum.py:62–75明确胜利脚本header HP0在旧标签下被当作0HP，fix1取最后战斗HP。这影响HP辅助目标，不是本批终局win标签出错。发布说明称Ironclad为该release continuation的EMA；**尚未证明这一辅助标签问题导致低胜率，必须用对照验证**。

两臂同一已冻结官方released EMA初始化、同训练seed协议/课程/优化参数/资源，仅HP-label-fix0 vs1，避免把“多训练了”与修复混淆；不同时启用boss2课程等其他因素。使用现有官方训练/导出，不另造大网络。单4060、最多2CPU worker；先10分钟纯吞吐/非有限值/显存稳定标定，按吞吐一次固定相同更新数（最多64次65536行/臂；硬GPU总预算2小时，若连最低可解释更新量都不够则只报可行性），不能以val胜负决定训练长度或best checkpoint。所有旧报告/权重保留，新目录输出；初始化tensor与bin parity先验证。

训练后再用**预先冻结全新**非reserved seed做有限完整run配对，至少64局/臂仍只是探索，按实测CPU玩法约额外20–60分钟，不能用这14root/旧confirm选checkpoint。训练吞吐尚未实测，2小时是硬预算而非完成承诺；不是把线性试验吞吐当PPO速度。primary仍最终A10win，内部HP目标修复不以floor或HP指标冒充目标改善。若无效果则此假说失败，不无限续训。当前不启动任何新训练/采集/policy实验，留给下一阶段执行。

