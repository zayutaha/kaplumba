import assert from "node:assert/strict";
import test from "node:test";
import {
  MLX_SPECULATIVE_TYPES,
  SPECULATIVE_TYPES,
  mlxDrafterChoices,
  normalizeRemovedSpeculativeMode,
  normalizeSpeculativeType,
  resolveSpeculativeType,
} from "../src/lib/speculative-modes.ts";

test("legacy MTP and DFlash preferences normalize to off", () => {
  for (const value of ["mtp", "draft-mtp", "mtp+ngram", "dflash", "draft-dflash"]) {
    assert.equal(normalizeRemovedSpeculativeMode(value), "off", value);
    assert.equal(normalizeSpeculativeType(value), "off", value);
    assert.equal(resolveSpeculativeType(value, "off", false), "off", value);
    assert.equal(resolveSpeculativeType(value, "off", true), "off", value);
  }
});

test("Auto cannot reach a removed backend drafter", () => {
  assert.equal(normalizeRemovedSpeculativeMode("auto"), "off");
  assert.equal(normalizeRemovedSpeculativeMode("default"), "off");
  assert.equal(normalizeSpeculativeType("mtp,ngram"), "off");
  assert.equal(normalizeSpeculativeType("unknown-mode"), "off");
  assert.equal(resolveSpeculativeType(null, "auto", false), "off");
  assert.equal(resolveSpeculativeType("auto", "off", true), "off");
  assert.ok(!SPECULATIVE_TYPES.includes("mtp" as never));
  assert.ok(!SPECULATIVE_TYPES.includes("dflash" as never));
  assert.ok(!MLX_SPECULATIVE_TYPES.includes("mtp" as never));
  assert.ok(!MLX_SPECULATIVE_TYPES.includes("dflash" as never));
});

test("MLX discovery offers retained drafter kinds only", () => {
  const choices = mlxDrafterChoices(
    [
      { repo: "old/mtp", kind: "mtp", named: true },
      { repo: "old/dflash", kind: "dflash", named: true },
      { repo: "kept/dspark", kind: "dspark", named: true },
      { repo: "kept/eagle", kind: "eagle3", named: true },
    ],
    "auto",
    null,
  );
  assert.deepEqual(choices.map(([repo]) => repo), ["kept/dspark", "kept/eagle"]);
});
