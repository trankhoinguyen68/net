import { chromium } from "playwright";
import { mkdir } from "fs/promises";
import path from "path";

const OUT = "C:\\opt\\cursor\\artifacts\\net-ui";
const BASE = process.env.UI_BASE ?? "http://localhost:5173";

const shots = [
  {
    name: "shop.png",
    url: `${BASE}/shop?size=xlarge&model=yolov8x`,
    waitFor: "text=YOLOv8x",
  },
  {
    name: "library.png",
    url: `${BASE}/library`,
    waitFor: "text=YOLOv8l",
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
  await page.waitForTimeout(600);
  await page.screenshot({ path: path.join(OUT, s.name) });
  console.log("wrote", path.join(OUT, s.name));
}

await browser.close();