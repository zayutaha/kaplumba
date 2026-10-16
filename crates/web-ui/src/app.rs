use gloo_events::EventListener;
use wasm_bindgen::JsCast;
use web_sys::{HtmlElement, KeyboardEvent};
use yew::prelude::*;

#[derive(Clone, Copy, PartialEq)]
enum Drawer {
    Chats,
    Settings,
}

#[function_component(App)]
pub(crate) fn app() -> Html {
    let drawer = use_state(|| None::<Drawer>);
    let sidebar_open = use_state(|| true);
    let close_drawer = {
        let drawer = drawer.clone();
        Callback::from(move |_| drawer.set(None))
    };
    let toggle_sidebar = {
        let sidebar_open = sidebar_open.clone();
        Callback::from(move |_| sidebar_open.set(!*sidebar_open))
    };
    let open_chats = {
        let drawer = drawer.clone();
        Callback::from(move |_| drawer.set(Some(Drawer::Chats)))
    };
    let open_settings = {
        let drawer = drawer.clone();
        Callback::from(move |_| drawer.set(Some(Drawer::Settings)))
    };

    {
        let drawer = drawer.clone();
        use_effect_with(*drawer, move |active| {
            let listener = active.and_then(|_| {
                let window = web_sys::window()?;
                if let Some(document) = window.document() {
                    if let Ok(Some(close_button)) =
                        document.query_selector(".drawer-open .icon-button")
                    {
                        if let Ok(button) = close_button.dyn_into::<HtmlElement>() {
                            let _ = button.focus();
                        }
                    }
                }
                let listener = EventListener::new(&window, "keydown", move |event| {
                    let Some(event) = event.dyn_ref::<KeyboardEvent>() else {
                        return;
                    };
                    if event.key() == "Escape" {
                        drawer.set(None);
                        return;
                    }
                    if event.key() != "Tab" {
                        return;
                    }
                    let Some(document) = web_sys::window().and_then(|window| window.document())
                    else {
                        return;
                    };
                    let Ok(nodes) = document.query_selector_all(
                        ".drawer-open button, .drawer-open textarea, .drawer-open a[href]",
                    ) else {
                        return;
                    };
                    let items: Vec<HtmlElement> = (0..nodes.length())
                        .filter_map(|index| nodes.item(index))
                        .filter_map(|node| node.dyn_into::<HtmlElement>().ok())
                        .filter(|item| {
                            !item.has_attribute("disabled") && item.get_client_rects().length() > 0
                        })
                        .collect();
                    if items.is_empty() {
                        return;
                    }
                    let active = document.active_element();
                    let current = active.and_then(|node| {
                        items.iter().position(|item| item.is_same_node(Some(&node)))
                    });
                    let next = if event.shift_key() {
                        current
                            .unwrap_or(0)
                            .checked_sub(1)
                            .unwrap_or(items.len() - 1)
                    } else {
                        current.map(|index| (index + 1) % items.len()).unwrap_or(0)
                    };
                    if current.is_none()
                        || (event.shift_key() && current == Some(0))
                        || (!event.shift_key() && current == Some(items.len() - 1))
                    {
                        event.prevent_default();
                        let _ = items[next].focus();
                    }
                });
                Some(listener)
            });
            move || drop(listener)
        });
    }

    html! {
        <main class={classes!("studio-shell", (!*sidebar_open).then_some("sidebar-collapsed"))}>
            <div class={classes!("drawer-scrim", drawer.is_some().then_some("visible"))} onclick={close_drawer.clone()} aria-hidden="true"></div>
            <aside class={classes!("sidebar", (!*sidebar_open).then_some("collapsed"), matches!(*drawer, Some(Drawer::Chats)).then_some("drawer-open"))} role={matches!(*drawer, Some(Drawer::Chats)).then_some("dialog")} aria-modal={matches!(*drawer, Some(Drawer::Chats)).then_some("true")} aria-label="Saved chats">
                <div class="sidebar-top">
                    <a class="brand" href="#" aria-label="Kaplumba home"><span class="brand-mark">{"k"}</span><span>{"kaplumba"}</span></a>
                    <button class="icon-button mobile-only" aria-label="Close chats" onclick={close_drawer.clone()}>{icon("close")}</button>
                    <button class="icon-button desktop-only" aria-label="Collapse sidebar" onclick={toggle_sidebar}>{icon("panel-left")}</button>
                </div>
                <button class="new-chat-button">{icon("plus")}<span>{"New"}</span><span class="shortcut">{"⌘ K"}</span></button>
                <div class="sidebar-section-heading"><span class="sidebar-label">{"CHATS AND TASKS"}</span><button class="icon-button" aria-label="Chat list options">{icon("sliders")}</button></div>
                <nav class="chat-list" aria-label="Recent conversations">
                    <div class="chat-empty">{"Your conversations will appear here."}</div>
                </nav>
                <div class="sidebar-bottom">
                    <div class="local-badge"><span class="status-dot"></span><span>{"Local model · Loading"}</span></div>
                    <div class="profile-row"><div class="avatar">{"K"}</div><div class="profile-copy"><strong>{"Kaplumba"}</strong><span>{"Private workspace"}</span></div><button class="icon-button" aria-label="Workspace menu">{icon("more")}</button></div>
                </div>
            </aside>

            <section class="main-column">
                <header class="topbar">
                    <div class="topbar-left">
                        <button class="icon-button mobile-only" aria-label="Open chats" onclick={open_chats}>{icon("menu")}</button>
                        <button class="chat-title" aria-label="Chat title menu"><span>{"New chat"}</span><span class="chevron">{"⌄"}</span></button>
                    </div>
                    <div class="topbar-right">
                        <button class="sampling-button" aria-label="Open sampling settings" onclick={open_settings}>{icon("sliders")}<span>{"Sampling"}</span></button>
                    </div>
                </header>
                <section class="conversation empty-conversation" aria-label="Conversation">
                    <div class="empty-state">
                        <div class="welcome-mark">{"✳"}</div>
                        <h1>{"What would you like to work on?"}</h1>
                    </div>
                    <div class="composer-wrap centered-composer">
                        <div class="composer">
                            <textarea aria-label="Message" placeholder="Message Kaplumba…" rows="1" />
                            <div class="composer-toolbar"><div class="composer-hint">{"Enter to send · Shift + Enter for a new line"}</div><div class="composer-actions"><button class="icon-button attach-button" aria-label="Attach file (unavailable)">{icon("plus")}</button><button class="send-button" aria-label="Send message">{icon("arrow-up")}</button></div></div>
                        </div>
                        <div class="privacy-note">{"Local model · Your chats stay on this device"}</div>
                    </div>
                </section>
            </section>

            <aside class={classes!("settings-panel", matches!(*drawer, Some(Drawer::Settings)).then_some("drawer-open"))} role={matches!(*drawer, Some(Drawer::Settings)).then_some("dialog")} aria-modal={matches!(*drawer, Some(Drawer::Settings)).then_some("true")} aria-label="Sampling settings">
                <div class="settings-header"><div><span class="settings-kicker">{"CONTROLS"}</span><h2>{"Sampling"}</h2></div><button class="icon-button" aria-label="Close settings" onclick={close_drawer}>{icon("close")}</button></div>
                <div class="settings-placeholder"><div class="settings-orbit">{icon("sliders")}</div><strong>{"Make it yours"}</strong><p>{"Temperature, top-p, top-k, min-p, repetition penalty, output length, and seed."}</p></div>
                <div class="settings-footer"><span class="status-dot"></span>{"Changes apply to the next response"}</div>
            </aside>
        </main>
    }
}

fn icon(name: &str) -> Html {
    let (view_box, path) = match name {
        "close" => ("0 0 24 24", "M18 6 6 18M6 6l12 12"),
        "plus" => ("0 0 24 24", "M12 5v14M5 12h14"),
        "panel-left" => ("0 0 24 24", "M4 5h16v14H4zM9 5v14"),
        "panel-right" => ("0 0 24 24", "M4 5h16v14H4zM15 5v14"),
        "menu" => ("0 0 24 24", "M4 6h16M4 12h16M4 18h16"),
        "sliders" => ("0 0 24 24", "M4 7h8m4 0h4M4 17h4m4 0h8M12 4v6M8 14v6"),
        "arrow-up" => ("0 0 24 24", "M12 19V5m-7 7 7-7 7 7"),
        "arrow-up-right" => ("0 0 24 24", "M7 17 17 7M7 7h10v10"),
        _ => ("0 0 24 24", "M5 12h14"),
    };
    html! { <svg viewBox={view_box} aria-hidden="true" focusable="false"><path d={path} /></svg> }
}
