// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ImageViewer } from "@/components/image-viewer";
import { useAppShellReadySignal } from "@/components/app-readiness";
import { AppSidebar } from "@/components/app-sidebar";
import { CommandPalette } from "@/components/command-palette";
import { Navbar } from "@/components/navbar";
import { SidebarEdgeTrigger } from "@/components/sidebar-edge-trigger";
import { SidebarInset, SidebarProvider } from "@/components/ui/sidebar";
import {
  AUTH_SESSION_CLEARED_EVENT,
  AUTH_SESSION_STORED_EVENT,
  hasAuthToken,
  hasSettledAuthSession,
  useIsAccountOwner,
} from "@/features/auth";
import {
  ChatPage,
  type ChatSearch,
  hydrateModelDisclaimerPreference,
  openFolderAsProject,
  StopRunningChatsDialog,
  useOpeningFolder,
  useChatRuntimeStore,
} from "@/features/chat";
import { FIND_SCOPE_ATTRIBUTE, FindInPage } from "@/features/find-in-page";
import { InterfaceZoom, zoomInterfaceFromMenu } from "@/features/interface-zoom";
import { bootstrapPersistedCredentials } from "@/features/credentials/bootstrap";
import { backfillModelOverrides } from "@/features/model-picker/api/migrate-model-overrides";
import { hydratePins } from "@/lib/pins-mirror";
import { usePersonalizationSync } from "@/features/profile";
import { RemoteCodeConsentDialog } from "@/features/security";
import {
  SETTINGS_TABS,
  SettingsDialogMount,
  settingsTabVisible,
  triggerShortcut,
  useHubSourceNotice,
  useSettingsDialogStore,
  useShortcut,
  useShortcutAvailable,
} from "@/features/settings";
import { useLowDiskNotice } from "@/features/settings/hooks/use-low-disk-notice";
import { useIsMobileShell } from "@/hooks/use-mobile";
import { useSidebarPin } from "@/hooks/use-sidebar-pin";
import { useTypeToActivate } from "@/hooks/use-type-to-activate";
import { type TranslationKey, useT } from "@/i18n";
import { createNavigationNonce } from "@/lib/navigation-nonce";
import {
  Outlet,
  createRootRoute,
  redirect,
  useMatches,
  useNavigate,
  useRouterState,
} from "@tanstack/react-router";
import { AnimatePresence, motion } from "motion/react";
import {
  lazy,

  type ReactNode,
  Suspense,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,

  useState,
} from "react";
import { AppProvider } from "../provider";
import { useDesktopShellReady } from "../desktop-shell-ready";
import { type HelpAction, helpActionAvailable, runHelpAction } from "@/components/help-actions";
import type { SettingsMenuAction } from "../app-menu-chords";
import { hasAppMenus, useAppMenuActions } from "../use-app-menu-actions";

declare module "@tanstack/react-router" {
  interface StaticDataRouteOption {
    title?: string;
    titleKey?: TranslationKey;
    isAuthFlow?: boolean;
  }
}

function RouteFallback() {
  const t = useT();

  return (
    <div className="flex h-full min-h-0 flex-1 items-center justify-center text-muted-foreground text-sm">
      {t("common.loading")}
    </div>
  );
}

// Retires the retained reload shell (public/reload-snapshot.js). It rides
// inside the route's own Suspense boundary, so a lazy page that is still
// resolving keeps the shell up instead of uncovering RouteFallback.
function InitialReadyPage({
  children,
}: {
  children: (signalReady: () => void) => ReactNode;
}) {
  return children(useAppShellReadySignal());
}

function ReloadSnapshotReady() {
  const signalReady = useAppShellReadySignal();
  useLayoutEffect(() => {
    signalReady();
  }, [signalReady]);
  return null;
}

// reload-snapshot.js runs outside React during pageswap. Mirror the in-memory privacy state onto
// the document so Temporary Chat is never serialized even briefly into sessionStorage.
function ReloadSnapshotPrivacy() {
  const incognito = useChatRuntimeStore((state) => state.incognito);

  useLayoutEffect(() => {
    document.documentElement.toggleAttribute(
      "data-reload-snapshot-private",
      incognito,
    );
    return () => {
      document.documentElement.removeAttribute(
        "data-reload-snapshot-private",
      );
    };
  }, [incognito]);

  return null;
}

function RouteBoundary({
  children,
  readyWhenCommitted = true,
}: {
  children: ReactNode;
  readyWhenCommitted?: boolean;
}) {
  return (
    <Suspense fallback={<RouteFallback />}>
      {readyWhenCommitted && <ReloadSnapshotReady />}
      {children}
    </Suspense>
  );
}


// Enabled once the session is settled, not once a token exists. The first read runs once per session, so a read
// refused mid password change would leave personalization unhydrated, and every save paused, until a reload. The
// pathname subscription re-reads the gate on the navigation that ends the change.
function PersonalizationSyncMount() {
  useRouterState({ select: (s) => s.location.pathname });
  usePersonalizationSync(hasSettledAuthSession());
  return null;
}

// A full disk is not a training problem, so the warning cannot live on the
// training route: it belongs to whichever route the user happens to be on when
// space runs out. Mounted here it subscribes once for the session, and stays
// subscribed across navigation, instead of coming and going with /studio.
function LowDiskNoticeMount() {
  useLowDiskNotice();
  return null;
}

function HubSourceNoticeMount() {
  useHubSourceNotice();
  return null;
}

// The chat settings are the installation's, and the Models page and the model
// picker read them too, so hydration cannot wait for ChatPage to mount.
function ChatSettingsHydrationMount() {
  const hydratePersistedSettings = useChatRuntimeStore(
    (state) => state.hydratePersistedSettings,
  );
  useEffect(() => {
    void hydratePersistedSettings();
    hydrateModelDisclaimerPreference().catch(() => undefined);
  }, [hydratePersistedSettings]);
  return null;
}


function CredentialBootstrapGate({
  active,
  children,
}: {
  active: boolean;
  children: ReactNode;
}) {
  return (
    <>
      <SettingsDialogMount active={active} />
      {children}
    </>
  );
}

const CHAT_ONLY_ALLOWED = new Set([
  "/",
  "/chat",
  "/projects",
  "/library",
  "/hub",
  "/login",
  "/signup",
  "/change-password",
  // Export stays reachable on chat-only hosts so the page can show its own grayed-out reason
  // instead of a silent redirect; it self-gates via export capability, so nothing runs.
  "/export",
  // Chat-only hosts serve the API like any other, so the monitor must be reachable there
  // or the overlay's "Expand" and the Settings API card redirect to /chat.
  "/api-monitor",
]);

// Paths that render their own "still checking" state and self-gate once the verdict lands.
// The redirect below is one-way, so acting on the pre-measurement guess strands a healthy host
// on /chat; these two wait it out instead. Everything else keeps the old behaviour.
// /video is allowed outright below, so this is in practice what keeps /studio off the guess. It
// stays listed so that admission is the only thing /video depends on, not both.
const SELF_GATED_WHILE_UNKNOWN = ["/studio", "/video"];

function waitsOutUnknownVerdict(pathname: string): boolean {
  return SELF_GATED_WHILE_UNKNOWN.some(
    (base) => pathname === base || pathname.startsWith(`${base}/`),
  );
}

function isChatOnlyAllowed(pathname: string): boolean {
  if (CHAT_ONLY_ALLOWED.has(pathname)) return true;
  if (pathname === "/data-recipes" || pathname.startsWith("/data-recipes/"))
    return true;
  // Images runs on CPU/MPS via the native sd.cpp engine, the very no-GPU setup it was added for. The chat-only flag is about training/export, so it must not redirect /images.
  if (pathname === "/images" || pathname.startsWith("/images/")) return true;
  // Audio inference is CPU-capable too: GGUF TTS through llama.cpp and STT through the whisper.cpp / mtmd sidecars.
  if (pathname === "/audio" || pathname.startsWith("/audio/")) return true;
  // Video follows /export: the page explains an unsupported host itself from the backend's video
  // verdict, and on Apple Silicon a chat-only host is where video works anyway. So a direct link
  // or a reload must reach VideoPage's gate, which self-gates on videoSupported.
  if (pathname === "/video" || pathname.startsWith("/video/")) return true;
  return false;
}

export const Route = createRootRoute({
  component: RootLayout,
});

const HIDDEN_NAVBAR_ROUTES = ["/login", "/change-password"];

// Fallback when no matched route declares a `staticData.title`.
const DEFAULT_DOCUMENT_TITLE = "Kaplumba";

function RootLayout() {
  const t = useT();
  const pathname = useRouterState({ select: (s) => s.location.pathname });
  const hideNavbar = HIDDEN_NAVBAR_ROUTES.includes(pathname);
  const routeOwnsReloadReadiness =
    pathname === "/hub" ||
    pathname === "/projects" ||
    pathname === "/export" ||
    pathname === "/studio" ||
    pathname === "/api-monitor" ||
    pathname === "/login" ||
    pathname === "/change-password" ||
    pathname === "/data-recipes" ||
    pathname.startsWith("/data-recipes/");
  const isAuthFlowRoute = useMatches({
    select: (matches) => matches.some((match) => match.staticData.isAuthFlow),
  });
  // Exact match: a prefix would treat /chatty as chat, hiding its not-found UI.
  const isChatRoute = pathname === "/chat";
  const { pinned, setPinned, togglePinned } = useSidebarPin();
  const navigate = useNavigate();

  // ChatPage is mounted persistently below (not via the /chat route) so an in-flight
  // generation survives leaving the tab: it mounts lazily on first /chat visit, then
  // stays mounted, its search frozen to the last /chat value while off-route.
  const rawSearch = useRouterState({ select: (s) => s.location.search }) as
    | Record<string, unknown>
    | undefined;
  const rawThread =
    typeof rawSearch?.thread === "string" ? rawSearch.thread : undefined;
  const rawCompare =
    typeof rawSearch?.compare === "string" ? rawSearch.compare : undefined;
  const rawNew = typeof rawSearch?.new === "string" ? rawSearch.new : undefined;
  const rawProject =
    typeof rawSearch?.project === "string" ? rawSearch.project : undefined;
  const liveChatSearch = useMemo<ChatSearch>(
    () => ({
      thread: rawThread,
      compare: rawCompare,
      new: rawNew,
      project: rawProject,
    }),
    [rawThread, rawCompare, rawNew, rawProject],
  );
  // Freeze the last /chat search and latch "mounted" via render-phase setState (React's "adjust
  // state during render" pattern), avoiding effects/refs. Empty until /chat is visited:
  // location.search is the raw URL's, not the matched route's, so seeding it would let another
  // route's ?project= stand in for a chat the user has never opened. The adjustment below fills it
  // on the first /chat render, so landing straight on /chat loses nothing.
  const [frozenChatSearch, setFrozenChatSearch] = useState<ChatSearch>({});
  const [chatMounted, setChatMounted] = useState(isChatRoute);
  if (isChatRoute && frozenChatSearch !== liveChatSearch) {
    setFrozenChatSearch(liveChatSearch);
  }
  if (isChatRoute && !chatMounted) {
    setChatMounted(true);
  }
  const chatSearch = isChatRoute ? liveChatSearch : frozenChatSearch;
  const shouldMountChat = isChatRoute || chatMounted;

  const isChatLike = true;
  const nonChatTopInset = "";

  useTypeToActivate();

  const matchedTitle = useMatches({
    select: (matches) => {
      for (let i = matches.length - 1; i >= 0; i--) {
        const { title, titleKey } = matches[i].staticData;
        if (titleKey) return t(titleKey);
        if (title) return title;
      }
      return null;
    },
  });

  const settingsDialogOpen = useSettingsDialogStore((s) => s.open);
  const documentTitle =
    settingsDialogOpen && !isAuthFlowRoute ? t("settings.title") : matchedTitle;

  useLayoutEffect(() => {
    document.title = documentTitle
      ? `${documentTitle} - ${DEFAULT_DOCUMENT_TITLE}`
      : DEFAULT_DOCUMENT_TITLE;
  }, [documentTitle]);

  // Settings predating the server override map live only here, so an API load would use
  // app defaults. Backfill once, after auth; pins are restored from the account's server copy.
  useEffect(() => {
    if (isAuthFlowRoute) {
      return;
    }
    void backfillModelOverrides();
    void hydratePins();
  }, [isAuthFlowRoute]);

  useEffect(() => {
    if (isAuthFlowRoute) {
      useSettingsDialogStore.getState().closeDialog();
    }
  }, [isAuthFlowRoute]);

  // Chords come from the shortcuts store (Settings -> Shortcuts), so a rebind
  // applies without a reload. The auth flow has no shell to act on.
  useShortcut(
    "openSettings",
    () => useSettingsDialogStore.getState().openDialog(),
    { enabled: !isAuthFlowRoute },
  );
  useShortcut(
    "openKeyboardShortcuts",
    () =>
      useSettingsDialogStore.getState().openDialog("keyboard-shortcuts"),
    { enabled: !isAuthFlowRoute },
  );
  /** Every "new chat" chord lands here. `incognito` skips history,
   *  `standalone` leaves the open project. */
  const startNewChat = (options?: {
    incognito?: boolean;
    standalone?: boolean;
  }) => {
    const chatRuntime = useChatRuntimeStore.getState();
    // The project on screen, which on Chat is the runtime's. The page keeps that in step with the
    // route, the inferred ones included: a thread or a compare pair opened without ?project= still
    // belongs to its project, and the page's own New chat button starts the next chat there.
    // Reading the search param instead would leave that project without being asked to. Off Chat
    // the page is hidden rather than unmounted, so its project is one the user cannot see and a new
    // chat belongs to none.
    const openProjectId = isChatRoute ? chatRuntime.activeProjectId : null;
    const projectId = options?.standalone ? null : openProjectId;
    chatRuntime.setActiveThreadId(null);
    chatRuntime.setActiveProjectId(projectId);
    chatRuntime.setIncognito(Boolean(options?.incognito));
    void navigate({
      to: "/chat",
      search: projectId ? { project: projectId } : { new: createNavigationNonce() },
    });
  };

  // Gated like the workspace chords below: /login has no shell, and /chat
  // bounces straight back off requireAuth.
  const routeShortcutEnabled = !isAuthFlowRoute && !settingsDialogOpen;
  useShortcut("newChat", () => startNewChat(), {
    enabled: routeShortcutEnabled,
  });
  useShortcut(
    "newTemporaryChat",
    () => startNewChat({ incognito: true, standalone: true }),
    { enabled: routeShortcutEnabled },
  );
  useShortcut("newStandaloneChat", () => startNewChat({ standalone: true }), {
    enabled: routeShortcutEnabled,
  });

  // The desktop File and View menus. Open Folder links the folder, so it needs path leases and RAG.
  const pathLeasesSupported = false;
  const ragUnavailable = true;
  const openingFolder = useOpeningFolder();
  const desktopShellReady = useDesktopShellReady();
  // Menu items for web shortcuts are live exactly while a mounted handler would take them.
  const sidebarMounted = useShortcutAvailable("toggleSidebar", hasAppMenus);
  const findMounted = useShortcutAvailable("findInPage", hasAppMenus);
  const previousChatMounted = useShortcutAvailable("previousChat", hasAppMenus);
  const nextChatMounted = useShortcutAvailable("nextChat", hasAppMenus);
  const viaShortcut = (id: Parameters<typeof triggerShortcut>[0], mounted: boolean) =>
    mounted ? () => void triggerShortcut(id) : null;
  // Help opens settings or a web page, so it works anywhere past sign-in.
  // Pages this account cannot open stay disabled, as in Go > Settings.
  const isOwner = useIsAccountOwner();
  const helpAction = (action: HelpAction) =>
    isAuthFlowRoute || !helpActionAvailable(action, isOwner) ? null : () => runHelpAction(action);
  // Workspaces for the Go menu, gated like their chords below.
  const goTo = (to: string) => () => void navigate({ to });
  const goAction = (enabled: boolean, go: () => void) => (enabled ? go : null);
  // Go > Settings: the pages this account can open.
  const settingsActions = Object.fromEntries(
    SETTINGS_TABS.map((tab) => [
      `settings-${tab}`,
      !isAuthFlowRoute && settingsTabVisible(tab, isOwner)
        ? () => useSettingsDialogStore.getState().openDialog(tab)
        : null,
    ]),
  ) as Record<SettingsMenuAction, (() => void) | null>;
  useAppMenuActions({
    "new-chat": routeShortcutEnabled ? () => startNewChat() : null,
    "new-temporary-chat": routeShortcutEnabled
      ? () => startNewChat({ incognito: true, standalone: true })
      : null,
    "open-folder":
      routeShortcutEnabled && pathLeasesSupported && !ragUnavailable && !openingFolder
        ? () =>
            void openFolderAsProject().then((project) => {
              if (!project) return;
              const chatRuntime = useChatRuntimeStore.getState();
              chatRuntime.setActiveThreadId(null);
              chatRuntime.setActiveProjectId(project.id);
              void navigate({ to: "/chat", search: { project: project.id } });
            })
        : null,
    "toggle-sidebar": viaShortcut("toggleSidebar", sidebarMounted),
    "find": viaShortcut("findInPage", findMounted),
    "previous-chat": viaShortcut("previousChat", previousChatMounted),
    "next-chat": viaShortcut("nextChat", nextChatMounted),
    "back": routeShortcutEnabled ? () => window.history.back() : null,
    "forward": routeShortcutEnabled ? () => window.history.forward() : null,
    "zoom-in": () => zoomInterfaceFromMenu(1),
    "zoom-out": () => zoomInterfaceFromMenu(-1),
    "actual-size": () => zoomInterfaceFromMenu(0),
    "help-documentation": helpAction("help-documentation"),
    "help-keyboard-shortcuts": helpAction("help-keyboard-shortcuts"),
    "help-whats-new": helpAction("help-whats-new"),
    "help-troubleshooting": helpAction("help-troubleshooting"),
    "help-system-status": helpAction("help-system-status"),
    "help-send-feedback": helpAction("help-send-feedback"),
    "go-chat": goAction(
      routeShortcutEnabled,
      () => void navigate({ to: "/chat", search: chatSearch }),
    ),
    ...settingsActions,
  } as any, desktopShellReady);

  // Workspaces. The shell is mounted on every route, so the chords live here.
  // Carry the frozen search back: a bare /chat is a fresh chat, so switching
  // away and back would drop the thread, compare pair or project.
  useShortcut(
    "switchToChat",
    () => void navigate({ to: "/chat", search: chatSearch }),
    { enabled: routeShortcutEnabled },
  );

  useEffect(() => {
    if (isChatRoute) return;
    const chatRuntime = useChatRuntimeStore.getState();
    // A URL-less chat's provider is keyed off the active thread id; clearing it
    // mid-generation would remount and cancel the stream. Only reset when idle.
    const anyRunning = Object.values(chatRuntime.runningByThreadId).some(
      Boolean,
    );
    if (anyRunning) return;
    chatRuntime.setActiveProjectId(null);
    chatRuntime.setActiveThreadId(null);
    chatRuntime.setIncognito(false);
  }, [isChatRoute]);

  const content = (
    <>
      <PersonalizationSyncMount />
      {/* Every route, sign-in included. */}
      <InterfaceZoom />
      <ReloadSnapshotPrivacy />
      {!isAuthFlowRoute && <ChatSettingsHydrationMount />}
      {!isAuthFlowRoute && <LowDiskNoticeMount />}
      <RemoteCodeConsentDialog />
      <StopRunningChatsDialog />
      <ImageViewer />
      {!hideNavbar && <CommandPalette />}
      {hideNavbar ? (
        <main className="flex-1 pt-[var(--studio-hidden-route-top-inset,0px)] [--studio-titlebar-height:var(--studio-hidden-route-top-inset,0px)]">
          <RouteBoundary readyWhenCommitted={!routeOwnsReloadReadiness}>
            <Outlet />
          </RouteBoundary>
        </main>
      ) : (
        <SidebarProvider
          pinned={pinned}
          setPinned={setPinned}
          togglePinned={togglePinned}
          className="!min-h-0 h-[calc(100dvh-var(--studio-titlebar-height,0px))] overflow-hidden"
        >
          <AppSidebar />
          <SidebarEdgeTrigger />
          <SidebarInset
            className={
              isChatLike
                ? "overflow-hidden"
                : "mt-[var(--studio-non-chat-scroller-top,0px)] overflow-y-auto"
            }
          >
            <Navbar />
            <div
              {...{ [FIND_SCOPE_ATTRIBUTE]: "" }}
              className={`relative flex min-h-0 min-w-0 flex-1 basis-0 flex-col ${isChatLike ? "overflow-hidden" : "overflow-visible"} ${isChatLike ? "" : nonChatTopInset}`}
            >
              <FindInPage enabled={routeShortcutEnabled} />
              {shouldMountChat && (
                <div
                  className={
                    isChatRoute
                      ? "flex min-h-0 min-w-0 flex-1 basis-0 flex-col overflow-hidden"
                      : "hidden"
                  }
                  inert={!isChatRoute || undefined}
                >
                  <ChatPage search={chatSearch} active={isChatRoute} />
                </div>
              )}
              {!isChatRoute && (
                <AnimatePresence initial={false} mode="popLayout">
                  <motion.div
                    key={pathname}
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    exit={{ opacity: 0 }}
                    transition={{ duration: 0.06 }}
                    className="flex min-h-0 min-w-0 flex-1 basis-0 flex-col overflow-visible"
                  >
                    <RouteBoundary readyWhenCommitted={!routeOwnsReloadReadiness}>
                      <Outlet />
                    </RouteBoundary>
                  </motion.div>
                </AnimatePresence>
              )}
            </div>
          </SidebarInset>
        </SidebarProvider>
      )}
      {!isAuthFlowRoute && <HubSourceNoticeMount />}
    </>
  );

  return (
    <AppProvider>
      <CredentialBootstrapGate active={!isAuthFlowRoute}>
        {content}
      </CredentialBootstrapGate>
    </AppProvider>
  );
}
