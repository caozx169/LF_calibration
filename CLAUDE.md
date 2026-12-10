# LF_calibration_v2

本目录对所有 agent 和人适用的工作约定在 AGENTS.md。本页在它之后只放 Claude Code 独有的规则，共性内容不在这里重复。

@AGENTS.md

## Claude Code 独有

### 子代理与模型

**Fable 子代理只在用户明确指定要问 Fable 的意见时使用。** 点名只对那一次有效；需要物理判断、独立复核、“要更强的模型”都不构成理由。新开、续跑、定时续跑、fork、继承会话模型、经 workflow 或 AgentDeck 派出，都算使用。

派发时显式写明模型，避免继承到 Fable：需要物理判断的工作和独立复核用 opus（复核也可以用 AGENTS.md “下结论之前”第 5 条列的 6.2 sol、6.2 astra），搜索、盘点、机械修改可以用更轻的模型。

### 复核

独立复核可直接用 `/claim-review`，它执行的就是 AGENTS.md 链接的那份复核清单。

### 记忆

本仓在 `.claude/settings.json` 里关了 auto memory（用户 2026-12-09 决定，Codex 同时关闭）。用户要“记住”的东西按性质写进 `AGENTS.md`、`docs/calibration/STATE.md`、使用手册或全局规则源 `~/.codex/common.md`。

### 长任务巡检

后台跑长任务（训练、渲染、远端评测、复核 worker）时，除了完成通知，再用 CronCreate 挂一个约 30 分钟一次的巡检（错开整点，如 `7,37 * * * *`），防止任务卡死不退出、通知永远不来；没有变化就一行带过，任务结束删掉 cron。LFdisp 96K 训练只盯前约 2 小时，结束时的评测与分析等用户叫（规则本体在 LFdisp 仓的 `AGENTS.md`）。
