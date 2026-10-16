// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type FineTuneFormat } from "@/features/chat";

export async function createFineTuneRecipeFromChats(
  _format: FineTuneFormat = "openai",
): Promise<string | null> {
  return null;
}

export async function loadFineTuneDatasetInTrainTab(
  _format: FineTuneFormat = "openai",
): Promise<boolean> {
  return false;
}
