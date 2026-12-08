// MB-03: run mobile.html's payload builders under Node with mocked browser events.
// Prints the built packets as JSON lines on stdout; tests/test_static_pages.py validates them with pydantic.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

const html = readFileSync(fileURLToPath(new URL("../../abraxas/io/static/mobile.html", import.meta.url)), "utf8");
const m = html.match(/<script id="payload-builder">([\s\S]*?)<\/script>/);
if (!m) { console.error("payload-builder script not found"); process.exit(1); }
const ctx = { module: { exports: {} } };
vm.runInNewContext(m[1], ctx);
const B = ctx.module.exports;

const timeOrigin = 1700000000000.5;
const ev = (i) => ({ timeStamp: 10 * i + 0.25, interval: 16,
  accelerationIncludingGravity: { x: 0.1, y: 0.2, z: 9.81 },
  rotationRate: { alpha: 90, beta: -1.5, gamma: 2.25 } });
const samples = [0, 1, 2].map(i => B.buildImuSample(ev(i), i, timeOrigin));
if (B.buildImuSample({ timeStamp: 1, accelerationIncludingGravity: null, rotationRate: null }, 9, 0) !== null) {
  console.error("null accelerationIncludingGravity must give null"); process.exit(1);
}
const pos = { timestamp: 1700000000999, coords: { latitude: 10.5, longitude: 20.25, altitude: null,
  accuracy: 4.2, altitudeAccuracy: null, heading: NaN, speed: null } };
const out = [
  B.buildImuBatch("node-test", samples),
  B.buildGnssFix(pos, 0),
  B.buildClockSync(timeOrigin, 123.4, 1700000000124),
  B.buildCalibration([9.8, 9.81, 9.79]),
];
for (const o of out) console.log(JSON.stringify(o));
