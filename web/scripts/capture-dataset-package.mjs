import { chromium } from "playwright";
import { mkdir } from "fs/promises";
import path from "path";

const OUT = "C:\\opt\\cursor\\artifacts\\net-ui";
const BASE = process.env.UI_BASE ?? "http://localhost:5173";

const shots = [
  {
    name: "dataset.png",
    url: `${BASE}/dataset?demo=classify`,
    waitFor: "text=đã gắn nhãn",
  },
  {
    name: "dataset-detect.png",
    url: `${BASE}/dataset?demo=detect`,
    waitFor: "text=xe máy",
  },
  {
    name: "package.png",
    url: `${BASE}/package?demo=done`,
    waitFor: "text=demo-detect-v1.net.zip",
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
  await page.waitForSelector(s.waitFor, { timeout: 20_000 });
  await page.waitForTimeout(500);
  await page.screenshot({
    path: path.join(OUT, s.name),
    fullPage: false,
  });
  console.log("wrote", path.join(OUT, s.name));
}

await browser.close();