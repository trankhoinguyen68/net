import { chromium } from "playwright";
import { mkdir } from "fs/promises";
import path from "path";
import { fileURLToPath } from "url";

const OUT = "C:\\opt\\cursor\\artifacts\\net-ui";
const BASE = process.env.UI_BASE ?? "http://localhost:4173";
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const sample = path.join(__dirname, "..", "public", "samples", "demo.svg");

await mkdir(OUT, { recursive: true });
const browser = await chromium.launch();
const page = await browser.newPage({
  viewport: { width: 1440, height: 900 },
  colorScheme: "dark",
});

await page.goto(`${BASE}/so-sanh`, { waitUntil: "networkidle" });
await page.waitForSelector("text=So sánh", { timeout: 15_000 });
await page.waitForSelector("text=person", { timeout: 15_000 });
await page.waitForTimeout(500);
await page.screenshot({
  path: path.join(OUT, "compare.png"),
  fullPage: false,
});
console.log("wrote", path.join(OUT, "compare.png"));

await page.goto(`${BASE}/hang-loat`, { waitUntil: "networkidle" });
await page.waitForSelector("text=Hàng loạt", { timeout: 15_000 });
const input = page.locator('input[type="file"][accept="image/*"]');
await input.setInputFiles([sample, sample]);
await page.getByRole("button", { name: "Chạy hàng loạt" }).click();
await page.waitForSelector("text=ms", { timeout: 20_000 });
await page.waitForTimeout(500);
await page.screenshot({
  path: path.join(OUT, "batch.png"),
  fullPage: false,
});
console.log("wrote", path.join(OUT, "batch.png"));

await browser.close();