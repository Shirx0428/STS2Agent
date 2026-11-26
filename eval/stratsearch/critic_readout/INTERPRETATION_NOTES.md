# 解释与provenance澄清（不改模型/数据/指标）
1. 原官方PWin只是已有训练分布下学到的状态值头；未证明已校准于当前A10 argmax-greedy，更不是所采动作Q。冻结config中baseline描述用V_greedy只是意图性简称，不应视为语义等式。此次只把它当公开冻结预测基线及启发式offset。真实Q标签仍严格来自所采动作后greedy的终局结果。
2. execution_source_manifest.json在00:18:27 HKT记录，流水线当时已开始。其note写“before extraction/training”过强；应按实际时间戳理解为运行中源码快照，不能作为提取前Python文件hash的时间证明。C#源码prebuild快照与模型配置确实在00:11、提取训练前冻结，现有文件/日志全部保留，不静默重写原记录。
3. validation固定20局未用于拟合/参数搜索，但其中4局pilot标签在先前数据覆盖阶段已经汇报，因此它不是未见的最终确认集。只训练1个预先固定readout，无val模型选择；8个confirm继续完全不碰。
