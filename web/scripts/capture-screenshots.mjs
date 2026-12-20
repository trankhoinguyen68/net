import { chromium } from "playwright";
import { mkdir } from "fs/promises";
import path from "path";

const OUT = "C:\\opt\\cursor\\artifacts\\net-ui";
const BASE = process.env.UI_BASE ?? "http://localhost:5173";

const shots = [
  { name: "thu.png", url: `${BASE}/?demo=1&infer=1`, wait: 2500 },
  { name: "shop.png", url: `${BASE}/shop`, wait: 600 },
  { name: "train.png", url: `${BASE}/train?advanced=1`, wait: 800 },
  { name: "train-history.png", url: `${BASE}/train?tab=history`, wait: 600 },
  { name: "api.png", url: `${BASE}/api`, wait: 600 },
  { name: "library.png", url: `${BASE}/library`, wait: 600 },
  { name: "projects.png", url: `${BASE}/projects`, wait: 600 },
  { name: "customize.png", url: `${BASE}/?customize=1`, wait: 800 },
];

await mkdir(OUT, { recursive: true });
const browser = await chromium.launch();
const page = await browser.newPage({
  viewport: { width: 1440, height: 900 },
});
page.setDefaultTimeout(60_000);

for (const s of shots) {
  await page.goto(s.url, { waitUntil: "networkidle" });
  await page.waitForTimeout(s.wait);
  const filePath = path.join(OUT, s.name);
  await page.screenshot({ path: filePath, fullPage: false });
  console.log("wrote", filePath);
}

await browser.close();