// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ShieldBanIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";

import { AlertDialog } from "@/components/ui/alert-dialog";
import {
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
} from "@/components/ui/dropdown-menu";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import {
  FullAccessConfirmContent,
  PermissionMenuLabel,
  PermissionModeMenuItems,
} from "./permission-mode-select";

export function BypassPermissionsMenuItem() {
  return null;
}

export function BypassPermissionsConfirmDialog() {
  return null;
}
