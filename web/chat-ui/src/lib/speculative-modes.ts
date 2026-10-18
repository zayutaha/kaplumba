// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/**
 * The speculative-decoding vocabulary shared by the model picker and chat.
 *
 * Lives in lib/, not in either feature: both read it, and a low-level module
 * like the chat runtime store cannot import the model-picker barrel (the
 * feature-boundary lint rule bans deep imports, and the barrel pulls the
 * picker's components back into an eval-time cycle with chat).
 *
 * The explicit mode vocabulary this frontend currently supports.
 */
export const SPECULATIVE_TYPES = [
  "dspark",
  "ngram",
  "off",
] as const;

/** Values only an MLX load reads (studio/backend/core/inference/mlx_speculative.py). */
export const MLX_ONLY_SPEC_TYPES = ["eagle3"] as const;

export const MLX_SPECULATIVE_TYPES = [
  "dspark",
  "eagle3",
  "ngram",
  "off",
] as const;

/** Map persisted/backend aliases for removed modes to a mode that cannot enable drafting. */
export function normalizeRemovedSpeculativeMode(value: string): string {
  const mode = value.trim().toLowerCase();
  return ["auto", "default", "mtp", "draft-mtp", "mtp+ngram", "dflash", "draft-dflash"].includes(mode)
    ? "off"
    : mode;
}

/** Canonicalize a persisted or backend mode; removed and unknown values become Off. */
export function normalizeSpeculativeType(
  value: string | null | undefined,
): string | null {
  if (value == null) return null;
  const mode = normalizeRemovedSpeculativeMode(String(value));
  if (!mode) return null;
  if (["off", "none", "disable", "disabled"].includes(mode)) return "off";
  if (mode === "dspark" || mode === "draft-dspark") return "dspark";
  if (["ngram", "ngram-mod", "ngram-simple"].includes(mode)) return "ngram";
  if (mode === "eagle3") return mode;
  const parts = mode
    .split(",")
    .map((part) => part.trim())
    .filter(Boolean);
  if (parts.some((part) => normalizeRemovedSpeculativeMode(part) === "off")) {
    return "off";
  }
  if (parts.some((part) => ["ngram", "ngram-mod", "ngram-simple"].includes(part))) {
    return "ngram";
  }
  return "off";
}

export interface MlxDrafter {
  repo: string;
  kind: string;
  /** False when the drafter only fits the model's architecture and is not named for it. */
  named: boolean;
}

/** Drafters the picker offers for a supported mode, plus an uncached saved choice. */
export function mlxDrafterChoices(
  drafters: readonly MlxDrafter[],
  mode: string,
  selected: string | null,
): [string, string][] {
  const choices = drafters
    .filter(
      (drafter) =>
        (mode === "auto" || drafter.kind === mode) &&
        drafter.kind !== "mtp" &&
        drafter.kind !== "dflash",
    )
    .map((drafter): [string, string] => [
      drafter.repo,
      drafter.named ? drafter.repo : `${drafter.repo} (same architecture)`,
    ]);
  return selected != null && !choices.some(([repo]) => repo === selected)
    ? [[selected, selected], ...choices]
    : choices;
}

/** Removed legacy modes must never be passed through to an MLX load. */
export function mlxSpeculativeMode(mode: string): string {
  return normalizeRemovedSpeculativeMode(mode);
}

/**
 * The retained modes that consume spec_draft_n_max, i.e. the ones that launch a drafter
 * with a configurable depth. Mirrors DRAFT_N_MAX_SPEC_TYPES in
 * studio/backend/utils/openai_auto_switch_settings.py.
 */
export const DRAFT_N_MAX_SPEC_TYPES: ReadonlySet<string> = new Set([
  "dspark",
  ...MLX_ONLY_SPEC_TYPES,
]);

export const DRAFTER_MODEL_SPEC_TYPES: ReadonlySet<string> = new Set([
  ...DRAFT_N_MAX_SPEC_TYPES,
]);

/** Resolve a model override or standing preference to a mode safe for this frontend. */
export function resolveSpeculativeType(
  chosen: string | null,
  standing: string,
  isMlx: boolean,
): string {
  const resolved = normalizeRemovedSpeculativeMode(
    chosen ?? (isMlx && standing === "ngram" ? "auto" : standing),
  );
  // Neither backend's Auto mode is constrained to the retained drafter set.
  const allowed = isMlx ? MLX_SPECULATIVE_TYPES : SPECULATIVE_TYPES;
  return (allowed as readonly string[]).includes(resolved)
    ? mlxSpeculativeMode(resolved)
    : "off";
}

/**
 * The modes that always launch a SEPARATE draft model, and so a second context
 * with its own KV cache for the draft cache dtype to apply to.
 *
 * These modes require a separate draft model and its own KV cache.
 */
export const SEPARATE_DRAFT_MODEL_SPEC_TYPES: ReadonlySet<string> = new Set([
  "dspark",
]);
