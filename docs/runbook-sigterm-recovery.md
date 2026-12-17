---
doc_id: fusion-mlx/runbook-sigterm-recovery
product: fusion-mlx
class: core
entry: service
doc_type: runbook
title:
  zh: "SIGTERM 终止前台服务后的安全恢复"
  en: "Safe recovery after SIGTERM kills a foreground-started server"
audience: operator
status: draft
version: 0.10.96
updated: 2026-12-17
owner: "@dahai"
source_of_truth:
  - start.sh
  - docs/troubleshooting.md
  - ../fusion-supervisor/README.md
related:
  - issue #2003
  - fusion-supervisor#223
---

# SIGTERM 终止前台服务后的安全恢复（Runbook）

## 症状

- `start.sh start` 报告 ready 但 `model_loaded=false`，随后数分钟内服务自行退出：
  `received SIGTERM from unknown (ppid=... is context, not the sender), initiating graceful shutdown`
- `start.sh status` 显示 Stopped，但启动时父进程已不存在。

**关键约束：日志里的 PPID 只是上下文，不是信号发送方。** 不要根据 PPID 推断是谁发的 SIGTERM（#1256 归因逻辑已明确说明这一点）。发送方只能从 supervisor 事件日志或发起方自己的记录确认。

## 恢复步骤（按顺序执行，不要跳步）

### 1. 先识别当前 lifecycle owner，再决定动作

```bash
# supervisor 视角：唯一权威状态
/Users/dahai/fusion/fusion-supervisor/target/release/fusion-sv status

# 本机还有没有残留的 watchdog / serve 进程（只按名字匹配，勿 ps 全表）
pgrep -fl "start.sh" | head
pgrep -fl "fusion_mlx" | head

# launchd 有没有接管（launchd 托管时手工 start 会与之竞争）
launchctl list 2>/dev/null | grep -i fusion | head
```

判读：

- `fusion-sv status` 显示该服务存在（Healthy/Failed/Stopped 均算"supervisor 认识它"）→ 用 `fusion-sv` 系列命令操作，**不要**再裸跑 `start.sh start`。
- supervisor 完全没有该服务记录且无残留进程 → 才可以走 `start.sh start`。

### 2. 保留 SIGTERM 证据（先取证，后恢复）

```bash
# 服务器侧证据：graceful shutdown 行 + 上下文
tail -100 ~/fusion/fusion-mlx/*.log 2>/dev/null | grep -E "SIGTERM|shutdown|chained_previous"

# supervisor 事件日志：ManualStop / ManualStart / AutoRestart 序列
#（事件存于 ~/.fusion-sv/ 下的历史库；status 输出的 last_restart 列即最近一条）
/Users/dahai/fusion/fusion-supervisor/target/release/fusion-sv status
```

把两边的原始行一起存档。`ManualStop` + 调用方 pid 说明是人为 stop；`AutoRestart` 说明是崩溃恢复链；两者都没有 → 记录为"发送方未识别"，**不要在事故记录里写 PPID 对应的进程是发送方**。

### 3. 用 supervisor 恢复（默认路径）

```bash
/Users/dahai/fusion/fusion-supervisor/target/release/fusion-sv up fusion-mlx
```

只执行一次，等待命令返回后再验证。**不要重复执行 `up`**：多个并发 `fusion-sv up` 会各自触发 `start.sh start`，其独立的 readiness/cleanup 路径会互相 SIGTERM 对方刚拉起的服务（并发缺陷见 fusion-supervisor#223）。

### 4. 验证 readiness + 已加载模型

```bash
# readiness（503 detail 会写明 loading/draining/dead 哪一种）
curl -s http://127.0.0.1:11434/health/ready

# 已加载模型清单（空 = 单模型还没加载完）
curl -s http://127.0.0.1:11434/v1/status

# 进程视角兜底
/Users/dahai/fusion/fusion-supervisor/target/release/fusion-sv status
```

验收口径：`/health/ready` 返回 `{"ready":true}` **且** `/v1/status` 的 `loaded_models` 非空（或与预期 lazy-load 策略一致）、连续两次探测间隔 30s 都通过（防瞬时态——#2003 里曾出现过单次 200 随后又被竞争方停掉的假恢复）。

## 禁止事项

- 禁止只看日志 PPID 就断定信号来源。
- 禁止在未查 supervisor 状态前裸跑第二次 `start.sh start`。
- 禁止连续多次 `fusion-sv up <svc>`（并发启动竞争，fusion-supervisor#223）。
- 禁止把单次 `/health/ready` 200 当作恢复完成。

## 相关

- fusion-mlx issue #2003（本 runbook 的来源事故）
- fusion-supervisor#223（并发 `up` 竞争缺陷，supervisor 侧修复）
- `docs/troubleshooting.md`（端口占用等常规症状）
