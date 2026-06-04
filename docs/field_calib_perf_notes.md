# Field Calibration 性能分析

以 1031 数据集 (54 stacks, 37 views, 12 blocks) 为基准, 总耗时 ~30 min。

## 时间分解

| 阶段 | 耗时 | 说明 |
|------|-----:|------|
| Corner detection | ~9 min (30%) | `detectCheckerboardPoints` 串行, ~10s/stack |
| Center GA ×2 | ~10 min (33%) | `ga()` 74 维, PopSize=50, ~51 generations 收敛 |
| Center fminsearch ×2 | ~6 min (20%) | Nelder-Mead, MaxFunEvals=1000 即触顶 |
| Block fitting | ~1 min (3%) | 12 blocks, 每块 per-view `fit()`, 快 |
| Diagnostics/save | ~1 min (3%) | Figure export + mat save |

center block 跑两遍是因为残差拒绝后 refit。

## 核心瓶颈

1. **`obj_aberration` 中 GA→fminsearch 串行双级优化** (占 53%)
   - 74 维 = 37 views × 2 (dx, dy) 的 offset
   - GA 每代 ~6s (PopSize=50, 每个 individual 调 `createFit`)
   - fminsearch 每步 ~0.18s, 但 MaxFunEvals=1000 太保守
   - center block 跑两遍 = 2 × (~5 + ~3) = ~16 min

2. **`detectCheckerboardPoints` 串行** (占 30%)
   - 每 stack 读 37 层 TIF, 拼成 4D array, 调一次检测
   - ~10s/stack, 纯串行

## 改进方向 (待实施)

- GA 替换为解析初始化 + 直接 NLLS (offset 物理意义清晰, 不需全局搜索)
- fminsearch 替换为 lsqnonlin (支持 Jacobian, 收敛更快)
- 角点检测 parfor 并行化
- 残差拒绝后不重跑 GA, 直接从上次 offset 出发做 local refine
