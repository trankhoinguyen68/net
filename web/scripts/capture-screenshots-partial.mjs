import { chromium } from "playwright";
import { mkdir } from "fs/promises";
import path from "path";

const OUT = "C:\\opt\\cursor\\artifacts\\net-ui";
const BASE = process.env.UI_BASE ?? "http://localhost:5173";

const shots = [
  {
    name: "api.png",
    url: `${BASE}/api`,
    waitFor: "text=LAN URLs",
  },
  {
    name: "projects.png",
    url: `${BASE}/projects`,
    waitFor: "text=Giao thông HCM",
  },
  {
    name: "train-history.png",
    url: `${BASE}/train?tab=history`,
    waitFor: "text=Xem trước",
  },
];

await mkdir(OUT, { recursive: true });
const browser = await chromium.launch();
const page = await browser.newPage({
  viewport: { width: 1440, height: 900 },
  colorScheme: "dark",
});

for (const s of shots) {
  await page.goto(s.url, { waitUntil: "networkidle" });
  await page.waitForSelector(s.waitFor, { timeout: 15_000 });
  await page.waitForTimeout(400);
  await page.screenshot({
    path: path.join(OUT, s.name),
    fullPage: false,
  });
  console.log("wrote", path.join(OUT, s.name));
}

await browser.close();