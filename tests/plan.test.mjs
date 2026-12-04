// node tests/plan.test.mjs
import assert from "node:assert/strict";
import { MODELS } from "../src/models.js";
import { makePlan, requirements, GB, MB } from "../src/plan.js";

const iphone = (id, gb = 1.0) => ({ id, name: "iPhone", pledgeBytes: gb * GB, maxBind: 256 * MB, webgpu: true });
const laptop = (id, gb = 4) => ({ id, name: "Mac", pledgeBytes: gb * GB, maxBind: 4 * GB, webgpu: true });
const m4 = MODELS["qwen3-4b-q4"];

const req = requirements(m4);
console.log("4B required GB", (req.total / GB).toFixed(2), Object.fromEntries(Object.entries(req).map(([k, v]) => [k, (v / GB).toFixed(2)])));
assert.ok(req.total > 1.5 * GB, "4B must exceed the iPhone tab limit");

// iPhone alone: refused (no coordinator, too little memory)
assert.equal(makePlan(m4, [iphone("a", 1.2)]).ok, false);
// two iPhones: refused (embedding needs a big buffer)
assert.equal(makePlan(m4, [iphone("a", 1.2), iphone("b", 1.2)]).ok, false);
// laptop with 2 GB + iPhone 1 GB: works, both hold layers
for (const policy of ["spread", "fewest"]) {
  const p = makePlan(m4, [iphone("phone", 1.0), laptop("mac", 2.6)], { policy });
  console.log(policy, p.ok ? p.chain.map((c) => `${c.id}:${c.lo}-${c.hi} ${(c.bytes / GB).toFixed(2)}GB`).join("  ") : p.reason);
  assert.ok(p.ok);
  assert.equal(p.chain[0].id, "mac");
  assert.equal(p.chain.at(-1).hi, m4.layers);
  for (let k = 1; k < p.chain.length; k++) assert.equal(p.chain[k].lo, p.chain[k - 1].hi);
  const pledge = { phone: 1.0 * GB, mac: 2.6 * GB };
  for (const c of p.chain) assert.ok(c.bytes <= pledge[c.id] * 0.92 + 1, `${c.id} over pledge`);
}
// laptop too small alone
assert.equal(makePlan(m4, [laptop("mac", 2)]).ok, false);
// laptop + 2 iPhones
const p3 = makePlan(m4, [laptop("mac", 2), iphone("p1", 1), iphone("p2", 1)]);
console.log("3 devices", p3.ok ? p3.chain.map((c) => `${c.id}:${c.lo}-${c.hi}`).join(" ") : p3.reason);
assert.ok(p3.ok);
// sanity model fits a laptop alone
assert.ok(makePlan(MODELS["qwen3-0.6b-q8"], [laptop("mac", 2)]).ok);
console.log("plan tests: PASS");
