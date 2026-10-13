# E46 同目标批量几何后端候选

现运行 solver 未改动。新模块只将既有训练帧 padding 后一次查询场，保持原 mask、FP32、每帧先均值再等权帧平均、Cgauge 与 along/transverse Charbonnier。

真实来源为 E38 的 20260526_2 packet，经当前 E46 source_data/eligible/index%5 分折。32帧的 fold0 实际训练25帧；未按预期26帧改名册。

原始合成、不等点数/部分视角mask合成、真实fold0三种输入，零/小/中 field及A/C扰动，分别比较 gauge、geometry、canonical geometry 的值及 field/A/C 梯度。

|输入|设备|原逐帧(ms)|批量(ms)|倍速|
|---|---|---:|---:|---:|
|synthetic_original|cpu|3.017|0.835|3.61|
|20260526_2_actual_fold0|cpu|19.139|3.081|6.21|

计时包括 canonical gauge 与 geometry 的前向/反向，不包括图像/优化器/完整 solver。GPU 上父进程同时运行，墙钟比值只代表这一有界比较。

数值容差：atol=2e-6、rtol=3e-5；逐项差异见 numerical_comparison.csv。批量化改变FP32归约/CUDA累加次序，不承诺逐位相同优化轨迹。父代理决定是否将其 opt-in 接入，本文没有替换正在运行的任何代码。

CPU的27项比较最大绝对差：目标值3.73e-9、field梯度5.22e-8、A梯度2.91e-11、C梯度2.98e-8。真实25帧中23帧各88点、两帧各80点，共2184点/17472有效视角点对；padding确实处理了真实不等长帧，未把它们重新按点数加权。

首次CPU+CUDA调用已分别完成三种输入的全部数值与梯度断言（每输入9项：三种参数扰动×三种目标）。CUDA原小合成的canonical gauge+geometry前后向为132.07→21.98ms（6.01×）。真实CUDA数值检查也通过后，父代理观察到并发计时影响主求解任务，要求结束本probe；仅本probe会话被中断，真实CUDA最终计时未完成，不报告该项速度。

CUDA的通过标记与部分计时保存在 cuda_interrupted_run.json；中断前尚未写CSV，不能给出CUDA逐项最大差，只有已完成断言的容差界。之后仅补跑CPU以落盘逐项差异。新模块的CLI默认改为CPU，CUDA检查需显式选择。建议父代理在完整fold保存后选择是否接入批量后端，保留原损失、原迭代/采样预算。
