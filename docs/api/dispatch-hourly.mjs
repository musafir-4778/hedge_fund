import { handleSchedule } from "@vercel/schedules";

const WORKFLOW_DISPATCH_URL =
  "https://api.github.com/repos/musafir-4778/hedge_fund/actions/workflows/market_daemon.yml/dispatches";

export const POST = handleSchedule(async (metadata) => {
  const scheduledMs = metadata?.scheduledAt ? metadata.scheduledAt.getTime() : Date.now();
  const ageMin = (Date.now() - scheduledMs) / 60000;
  if (ageMin > 45) {
    console.warn(`[dispatch-hourly] Skipping stale replay (${ageMin.toFixed(1)}m old) exec=${metadata?.executionId}`);
    return;
  }

  const token = process.env.GITHUB_DISPATCH_TOKEN;
  if (!token) {
    console.warn("[dispatch-hourly] GITHUB_DISPATCH_TOKEN env var missing; skipping GitHub dispatch.");
    return;
  }

  const resp = await fetch(WORKFLOW_DISPATCH_URL, {
    method: "POST",
    headers: {
      "Accept": "application/vnd.github+json",
      "Authorization": `Bearer ${token}`,
      "X-GitHub-Api-Version": "2022-11-28",
      "User-Agent": "wealth-agent-monitor-scheduler/1.0",
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      ref: "main",
      inputs: { job_type: "hourly" },
    }),
  });

  if (!resp.ok) {
    const errText = await resp.text().catch(() => "");
    console.error(`[dispatch-hourly] GitHub dispatch failed HTTP ${resp.status}: ${errText}`);
    throw new Error(`GitHub dispatch failed: HTTP ${resp.status}`);
  }

  console.log(
    `[dispatch-hourly] Triggered market_daemon.yml (HTTP ${resp.status}) sched=${metadata?.scheduledAt?.toISOString()} exec=${metadata?.executionId}`
  );
});
