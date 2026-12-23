# 量化看板外部定时触发配置（北京时间）

## 先做什么
1. 确认本次修复审核通过并推送 main。原生 GitHub cron 保留为备用，不需要关闭。
2. 打开 [GitHub fine-grained PAT](https://github.com/settings/personal-access-tokens/new)，新建专用 token（建议90天内到期），资源所有者选择自己的账户，Repository access 选 Only select repositories，仅选 a-share-quant-agent；Repository permissions → Actions → Read and write。其他可选权限保持 No access（Metadata read 属必需默认权限）。不要使用全仓库经典 token；不要把 token 发给聊天、写进代码/URL/日志。
3. GitHub 的 daily.yml 已启用 workflow_dispatch，历史存在成功的手动运行 [2026-12-16](https://github.com/joelf900807-maker/a-share-quant-agent/actions/runs/49782222213)。本次仅做只读确认，未实际触发、更未修改账本。

## 最简单方案：cron-job.org（免费）
注册/登录 https://cron-job.org/，在 Dashboard 选择 Create cronjob，建三个任务，名称例如「量化18:15」「量化20:00」「量化盘前08:30」。以下配置完全相同，仅时间不同：

- URL: https://api.github.com/repos/joelf900807-maker/a-share-quant-agent/actions/workflows/daily.yml/dispatches
- HTTP method: POST（Advanced）
- 请求 Header：
  - Authorization: Bearer <专用 fine-grained token>
  - Accept: application/vnd.github+json
  - X-GitHub-Api-Version: 2026-03-10
  - Content-Type: application/json
- Request body（JSON）：{"ref":"main"}
- Time zone：Asia/Shanghai
- Execution schedule 使用自定义周一到周五：
  - 18:15：每日收盘主任务（15 18 * * 1-5）
  - 20:00：晚间备用（0 20 * * 1-5）
  - 08:30：下一交易日盘前备用（30 8 * * 1-5；周一对应上周五）
- 通知：建议仅失败和恢复时提醒；避免记录含认证信息的请求，不开启保存响应内容。
- 如果界面只允许 UTC，三个 cron 分别为 15 10 * * 1-5、0 12 * * 1-5、30 0 * * 1-5。
- 服务只能按工作日触发；节假日由本项目共享交易所日历门禁判断是否已有最新报告，已有就自动跳过。不按调休工作日交易。
- 保存后等待第一次调度，或在修复已推送且确认可以启动当日任务后进行一次测试运行。成功 HTTP 2xx（经典 API 通常204；新 API可能200）只是 GitHub 接受触发，不代表任务完成。
- 在 [Actions 运行列表](https://github.com/joelf900807-maker/a-share-quant-agent/actions/workflows/daily.yml) 检查对应 workflow_dispatch 的运行及结论，然后查报告和账本日期及 GitHub Pages 部署。成功跳过不产生 commit；未取到目标日期会失败、保留上次结果。
- 到期提前轮换/撤销 PAT，同时更新三个任务，或直接关闭三个任务。若不愿把 token 存在第三方 cron 服务，选下面方案。

## 更安全方案：Cloudflare Workers Cron（免费额度内）
使用 Cloudflare 账户创建**专用** Worker，部署下面代码；不需要服务器、电脑常开或公开 HTTP 入口。Worker → Settings → Variables and Secrets → Add → Secret，名称 GITHUB_TOKEN、值填上述专用 PAT（不要贴到代码里）。Triggers → Cron Triggers 添加 UTC 三条：15 10 * * 1-5、0 12 * * 1-5、30 0 * * 1-5。Cloudflare 定时触发本身也不承诺绝对准点，配置生效可能需要等待。

```js
export default {
  async scheduled(controller, env, ctx) {
    const response = await fetch(
      "https://api.github.com/repos/joelf900807-maker/a-share-quant-agent/actions/workflows/daily.yml/dispatches",
      {
        method: "POST",
        headers: {
          "Authorization": "Bearer " + env.GITHUB_TOKEN,
          "Accept": "application/vnd.github+json",
          "X-GitHub-Api-Version": "2026-03-10",
          "Content-Type": "application/json",
          "User-Agent": "quant-daily-scheduler"
        },
        body: JSON.stringify({ref: "main"})
      }
    );
    if (!response.ok) throw new Error("GitHub dispatch HTTP " + response.status);
    console.log("dispatch accepted", controller.cron, response.status);
  }
};
```

## 注意
- 两种方案二选一即可，不同时启用；保留原生 cron 作为兜底。工作流并发组继续串行化，启动时取 main 最新状态。
- 外部触发比原生 GitHub cron 更可控，但仍可能遇到 GitHub runner 排队、数据源错误；无法保证 09:25 前完成。原有 09:25 前双重发布时间校验丝毫不放宽，晚到只做符合规则的结算，不补造挂单。
- BaoStock 黑名单是供应商明确拒绝，短时间反复重试不能恢复，应等待后续触发，必要时联系官方。新日志记录错误类型和次数；不绕过限制。
- 共享休市日历现已覆盖至 2027-12-31；须在交易所正式 2028 日历公告发布后更新共享日历，未知年份仍停止发单，不能猜。
- 资料：[GitHub workflow dispatch REST API](https://docs.github.com/en/rest/actions/workflows?apiVersion=2026-03-10#create-a-workflow-dispatch-event)；[cron-job.org 文档](https://docs.cron-job.org/rest-api.html)；[Cloudflare Cron Triggers](https://developers.cloudflare.com/workers/configuration/cron-triggers/)；[Cloudflare Secrets](https://developers.cloudflare.com/workers/configuration/secrets/)。
