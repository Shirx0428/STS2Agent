# 新64独立world的离线全合法选牌分支标签

冻结于2026-11-17T02:31:43.115587+08:00 HKT。Pilot8独立world中6到root，2/6有终局分歧，24有效分支，177/177检查通过，故进行一次固定64新world有界采集。不是按新批胜负挑seed；全部64 seed/key/K已冻结。48train16validation按3:1交错，原confirm8不动，pilot不混成独立验证。

K~Uniform1..12独立于游戏seed/RNG；最多一个root/完整world，未到K保留不替换。所有合法候选含Skip逐一真实执行后greedy到终局，兄弟同split。无fork/无未来重采样，无在线分支结果选择。公开输入与private RNG/未来标签隔离，原策略/权重冻结，多房间search继续禁用。

最多2CPU父进程，每过程120秒+3秒清理。硬截止2026-11-17T04:01:43.115587+08:00 HKT，2026-11-17T03:58:43.115587+08:00停止新任务，总90分钟不重置；process/engine错误或非预期censor停止加任务并保存partial。完成前缀与缺失均报告，不挑快完成样本。

原小试wall 398.17秒×8，点估计53.1分钟，规划45–80分钟，非保证。结束自动summary/DONE/README/DRIVER_DONE。不重试、不加批、不训练/部署/性能试验。有效样本数按独立world/root，不按兄弟branch数量夸大。

provenance：使用小试同一label-only DLL ed012cb90cb765464191f4704fa369288585fa615ec4c995592abdcd6cae6ec0，原DLL参考的ci-source-sha参数已纠正为原编译源码manifest摘要；小试历史错误元数据与erratum留存，不改原数据。
