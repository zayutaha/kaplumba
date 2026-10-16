// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { SettingsTab } from "./stores/settings-dialog-store";

export const ALLOWED_SETTINGS_TABS: ReadonlySet<SettingsTab> = new Set<SettingsTab>([
  "general",
  "appearance",
  "chat",
  "keyboard-shortcuts",
  "about",
]);

export function settingsTabVisible(tab: SettingsTab, _isOwner: boolean): boolean {
  return ALLOWED_SETTINGS_TABS.has(tab);
}

// A deep link or a stale stored tab lands on General.
export function resolveSettingsTab(requested: SettingsTab, isOwner: boolean): SettingsTab {
  return settingsTabVisible(requested, isOwner) ? requested : "general";
}

