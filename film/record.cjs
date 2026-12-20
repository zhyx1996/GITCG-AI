#!/usr/bin/env node
"use strict";

const { chromium } = require("playwright");
const crypto = require("node:crypto");
const fs = require("node:fs");
const http = require("node:http");
const path = require("node:path");

function parseArguments(argv) {
  const result = { mode: "preview", dir: process.cwd(), browser: "", proxy: "" };
  for (let index = 0; index < argv.length; index += 1) {
    const flag = argv[index];
    if (!["--mode", "--dir", "--browser", "--proxy"].includes(flag)) {
      throw new Error(`Unknown option: ${flag}`);
    }
    const value = argv[++index];
    if (!value) throw new Error(`Missing value for ${flag}`);
    result[flag.slice(2)] = value;
  }
  if (!["preview", "warm", "ending", "review"].includes(result.mode)) {
    throw new Error("Mode must be preview, warm, ending, or review");
  }
  result.dir = path.resolve(result.dir);
  return result;
}

const options = parseArguments(process.argv.slice(2));
const pages = {
  "/": ["text/html", "index.html"],
  "/ui.js": ["text/javascript", "ui.js"],
  "/timeline.json": ["application/json", "timeline.json"],
};

const server = http.createServer((request, response) => {
  const entry = pages[request.url];
  if (!entry) {
    response.writeHead(404);
    response.end();
    return;
  }
  const [contentType, filename] = entry;
  response.writeHead(200, { "Content-Type": `${contentType}; charset=utf-8` });
  response.end(fs.readFileSync(path.join(options.dir, filename)));
});

server.listen(0, "127.0.0.1", async () => {
  const launch = {
    args: ["--disable-background-timer-throttling", "--disable-renderer-backgrounding"],
  };
  if (options.browser) launch.executablePath = options.browser;
  if (options.proxy) {
    launch.proxy = { server: options.proxy, bypass: "127.0.0.1,localhost" };
  }
  const browser = await chromium.launch(launch);
  try {
    const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
    const assets = path.join(options.dir, "assets");
    fs.mkdirSync(assets, { recursive: true });
    page.on("pageerror", (error) => console.error("page error:", error.message));
    page.on("console", (event) => {
      if (event.type() === "error") console.error("browser:", event.text().slice(0, 180));
    });
    await page.route(/^https:\/\/(ui-assets|static-data)\.piovium\.org\//, async (route) => {
      const url = route.request().url();
      const svg = url.match(/\/([\w-]+\.svg)\.webp$/);
      const preparedSvg = svg && path.resolve(
        __dirname, "..", ".assets", "piovium-upstream", "packages", "web-ui-core", "src", "svg", svg[1],
      );
      if (preparedSvg && /CountHint/.test(preparedSvg) && fs.existsSync(preparedSvg)) {
        return route.fulfill({
          path: preparedSvg,
          contentType: "image/svg+xml",
          headers: { "Access-Control-Allow-Origin": "*" },
        });
      }
      const base = path.join(
        assets,
        crypto.createHash("sha1").update(url).digest("hex"),
      );
      if (fs.existsSync(`${base}.json`)) {
        const metadata = JSON.parse(fs.readFileSync(`${base}.json`, "utf8"));
        return route.fulfill({
          path: base,
          contentType: metadata.type,
          headers: { "Access-Control-Allow-Origin": "*" },
        });
      }
      for (let attempt = 0; attempt < 3; attempt += 1) {
        try {
          const reply = await route.fetch({ timeout: 25000 });
          if (reply.ok()) {
            const type = reply.headers()["content-type"] || "application/octet-stream";
            fs.writeFileSync(base, await reply.body());
            fs.writeFileSync(`${base}.json`, JSON.stringify({ url, type }));
            return route.fulfill({
              response: reply,
              headers: { "Access-Control-Allow-Origin": "*", "Content-Type": type },
            });
          }
        } catch (error) {
          console.error("asset retry:", url, error.message.slice(0, 100));
        }
      }
      console.error("asset unavailable:", url);
      return route.continue();
    });

    await page.goto(`http://127.0.0.1:${server.address().port}/`);
    await page.waitForFunction(() => window.ready);
    if (options.mode === "warm") {
      await page.evaluate(() => window.warm());
      await page.waitForLoadState("networkidle", { timeout: 60000 });
      await page.screenshot({ path: path.join(options.dir, "warm.png") });
    } else if (options.mode === "preview") {
      await page.evaluate(() => window.preview());
      await page.waitForTimeout(5000);
      await page.screenshot({ path: path.join(options.dir, "preview.png") });
    } else if (options.mode === "ending") {
      await page.evaluate(() => window.previewLast());
      await page.screenshot({ path: path.join(options.dir, "ending-before.png") });
      await page.evaluate(() => window.previewWinner());
      await page.screenshot({ path: path.join(options.dir, "ending-after.png") });
    } else {
      const session = await page.context().newCDPSession(page);
      const directory = path.join(options.dir, "review-frames");
      fs.mkdirSync(directory, { recursive: true });
      const times = [];
      session.on("Page.screencastFrame", (frame) => {
        session.send("Page.screencastFrameAck", { sessionId: frame.sessionId }).catch(() => {});
        fs.writeFileSync(
          path.join(directory, `${times.length}.jpg`),
          Buffer.from(frame.data, "base64"),
        );
        times.push(frame.metadata.timestamp * 1000);
      });
      await session.send("Page.startScreencast", {
        format: "jpeg", quality: 95, maxWidth: 1920, maxHeight: 1080, everyNthFrame: 1,
      });
      await page.waitForTimeout(360);
      const record = await page.evaluate(() => window.runMovie());
      await session.send("Page.stopScreencast");
      fs.writeFileSync(
        path.join(options.dir, "review.json"),
        JSON.stringify({ ...record, times }),
      );
      console.log(
        `frames=${times.length} duration=${record.finish - record.begin}ms cues=${record.cues.length}`,
      );
    }
  } catch (error) {
    console.error(error);
    process.exitCode = 1;
  } finally {
    await browser.close();
    server.close();
  }
});

