use crate::components::composer::Composer;
use crate::components::settings::SettingsPanel;
use crate::components::sidebar::ChatList;
use crate::components::transcript::{Transcript, TranscriptMessage};
use crate::{state, transport};
use futures_channel::mpsc::UnboundedSender;
use futures_util::{SinkExt, StreamExt};
use gloo_events::EventListener;
use kaplumba_chat_protocol::{
    ChatRecord, ModelState, ModelStatus, Role, RunAction, RunRequest, SamplingSettings,
    StreamCommand, StreamEvent, TurnStatus,
};
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::spawn_local;
use web_sys::{HtmlElement, HtmlTextAreaElement, InputEvent, KeyboardEvent};
use yew::prelude::*;

#[derive(Clone, Copy, PartialEq)]
enum Drawer {
    Chats,
    Settings,
}

#[derive(Clone, PartialEq)]
enum PendingNavigation {
    New,
    Select(String),
    Delete(String),
}

#[derive(Clone, PartialEq)]
enum RunIntent {
    Send,
    Edit(String),
    Regenerate(String),
}

#[function_component(App)]
pub(crate) fn app() -> Html {
    let drawer = use_state(|| None::<Drawer>);
    let sidebar_open = use_state(|| true);
    let model = use_state(|| None::<ModelStatus>);
    let chats = use_state(Vec::<ChatRecord>::new);
    let selected = use_state(|| None::<ChatRecord>);
    let draft = use_state(String::new);
    let pending_run_intent = use_state(|| None::<RunIntent>);
    let error = use_state(|| None::<String>);
    let busy = use_state(|| false);
    let pending_navigation = use_state(|| None::<PendingNavigation>);
    let run_id = use_state(|| None::<String>);
    let commands = use_state(|| None::<UnboundedSender<gloo_net::websocket::Message>>);
    let cancel_requested = use_state(|| false);
    let streaming_text = use_state(|| None::<String>);
    let ttft_ms = use_state(|| None::<f64>);
    let decode_tps = use_state(|| None::<f64>);
    let saving_settings = use_state(|| false);
    let settings_error = use_state(|| None::<String>);
    let settings_draft = use_state(SamplingSettings::default);
    let system_prompt_draft = use_state(String::new);

    {
        let settings_draft = settings_draft.clone();
        let system_prompt_draft = system_prompt_draft.clone();
        let incoming = selected
            .as_ref()
            .map(|chat| (chat.settings.clone(), chat.system_prompt.clone()));
        use_effect_with(incoming, move |incoming| {
            if let Some((settings, prompt)) = incoming {
                settings_draft.set(settings.clone());
                system_prompt_draft.set(prompt.clone());
            } else {
                settings_draft.set(SamplingSettings::default());
                system_prompt_draft.set(String::new());
            }
            || ()
        });
    }

    {
        let model = model.clone();
        let chats = chats.clone();
        let selected = selected.clone();
        let error = error.clone();
        use_effect_with((), move |_| {
            spawn_local(async move {
                if let Err(message) = transport::establish_session().await {
                    error.set(Some(message));
                    return;
                }
                let (status, history) =
                    futures_util::join!(transport::status(), transport::list_chats());
                match status {
                    Ok(mut status) => {
                        model.set(Some(status.clone()));
                        while status.state == ModelState::Loading {
                            gloo_timers::future::TimeoutFuture::new(1000).await;
                            match transport::status().await {
                                Ok(next) => {
                                    status = next;
                                    model.set(Some(status.clone()));
                                }
                                Err(message) => {
                                    error.set(Some(message));
                                    break;
                                }
                            }
                        }
                    }
                    Err(message) => {
                        error.set(Some(message));
                        return;
                    }
                }
                match history {
                    Ok(history) => {
                        if let Some(first) = history.first() {
                            match transport::get_chat(&first.id).await {
                                Ok(chat) => selected.set(Some(chat)),
                                Err(message) => error.set(Some(message)),
                            }
                        }
                        chats.set(history);
                    }
                    Err(message) => error.set(Some(message)),
                }
            });
            || ()
        });
    }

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

    let navigate = {
        let busy = busy.clone();
        let pending = pending_navigation.clone();
        let cancel_requested = cancel_requested.clone();
        let commands = commands.clone();
        let run_id = run_id.clone();
        let chats = chats.clone();
        let selected = selected.clone();
        let error = error.clone();
        let drawer = drawer.clone();
        let pending_run = pending_run_intent.clone();
        Callback::from(move |action: PendingNavigation| {
            if *busy {
                pending.set(Some(action));
                cancel_requested.set(true);
                if let (Some(sender), Some(id)) = (commands.as_ref(), run_id.as_ref()) {
                    if let Ok(message) =
                        transport::text_message(&StreamCommand::Cancel { run_id: id.clone() })
                    {
                        let _ = sender.unbounded_send(message);
                    }
                }
            } else {
                let chats = chats.clone();
                let selected = selected.clone();
                let error = error.clone();
                let drawer = drawer.clone();
                let pending_run = pending_run.clone();
                spawn_local(async move {
                    perform_navigation(action, chats, selected, error, drawer, pending_run).await;
                });
            }
        })
    };

    {
        let busy = *busy;
        let pending = (*pending_navigation).clone();
        let pending_state = pending_navigation.clone();
        let chats = chats.clone();
        let selected = selected.clone();
        let error = error.clone();
        let drawer = drawer.clone();
        let pending_run = pending_run_intent.clone();
        use_effect_with((busy, pending), move |(busy, pending)| {
            if !*busy {
                if let Some(action) = pending.clone() {
                    pending_state.set(None);
                    let chats = chats.clone();
                    let selected = selected.clone();
                    let error = error.clone();
                    let drawer = drawer.clone();
                    let pending_run = pending_run.clone();
                    spawn_local(async move {
                        perform_navigation(action, chats, selected, error, drawer, pending_run)
                            .await;
                    });
                }
            }
            || ()
        });
    }

    let new_chat = {
        let model = model.clone();
        let error = error.clone();
        let navigate = navigate.clone();
        Callback::from(move |_| {
            if !model
                .as_ref()
                .is_some_and(|status| status.state == ModelState::Ready)
            {
                error.set(Some("The local model is not ready yet.".into()));
                return;
            }
            navigate.emit(PendingNavigation::New);
        })
    };

    let select_chat = {
        let navigate = navigate.clone();
        Callback::from(move |id: String| {
            navigate.emit(PendingNavigation::Select(id));
        })
    };

    let rename_chat = {
        let chats = chats.clone();
        let selected = selected.clone();
        let error = error.clone();
        let busy = busy.clone();
        Callback::from(move |id: String| {
            if *busy {
                return;
            }
            let Some(current) = chats.iter().find(|chat| chat.id == id).cloned() else {
                return;
            };
            let Some(window) = web_sys::window() else {
                return;
            };
            let Ok(Some(title)) =
                window.prompt_with_message_and_default("Rename conversation", &current.title)
            else {
                return;
            };
            let title = title.trim().to_owned();
            if title.is_empty() || title == current.title {
                return;
            }
            let chats = chats.clone();
            let selected = selected.clone();
            let error = error.clone();
            spawn_local(async move {
                match transport::rename_chat(&current.id, current.revision, &title).await {
                    Ok(updated) => {
                        let mut list = (*chats).clone();
                        state::replace_chat(&mut list, updated.clone());
                        chats.set(list);
                        if selected.as_ref().is_some_and(|chat| chat.id == updated.id) {
                            selected.set(Some(updated));
                        }
                        error.set(None);
                    }
                    Err(message) => {
                        error.set(Some(message));
                        if let Ok(fresh) = transport::get_chat(&current.id).await {
                            let mut list = (*chats).clone();
                            state::replace_chat(&mut list, fresh.clone());
                            chats.set(list);
                            if selected.as_ref().is_some_and(|chat| chat.id == fresh.id) {
                                selected.set(Some(fresh));
                            }
                        }
                    }
                }
            });
        })
    };

    let delete_chat = {
        let chats = chats.clone();
        let navigate = navigate.clone();
        Callback::from(move |id: String| {
            let title = chats
                .iter()
                .find(|chat| chat.id == id)
                .map_or_else(|| "this conversation".to_owned(), |chat| chat.title.clone());
            let confirmed = web_sys::window()
                .and_then(|window| {
                    window
                        .confirm_with_message(&format!("Delete ‘{title}’? This cannot be undone."))
                        .ok()
                })
                .unwrap_or(false);
            if confirmed {
                navigate.emit(PendingNavigation::Delete(id));
            }
        })
    };

    let on_edit_message = {
        let pending = pending_run_intent.clone();
        let draft = draft.clone();
        let busy = busy.clone();
        let error = error.clone();
        Callback::from(
            move |(id, content, has_later_turns): (String, String, bool)| {
                if *busy {
                    return;
                }
                if has_later_turns {
                    let confirmed = web_sys::window()
                        .and_then(|window| {
                            window
                                .confirm_with_message(
                                    "Editing this message will remove all later turns. Continue?",
                                )
                                .ok()
                        })
                        .unwrap_or(false);
                    if !confirmed {
                        return;
                    }
                }
                pending.set(Some(RunIntent::Edit(id)));
                draft.set(content);
                error.set(None);
            },
        )
    };

    let on_input = {
        let draft = draft.clone();
        Callback::from(move |event: InputEvent| {
            let textarea: HtmlTextAreaElement = event.target_unchecked_into();
            draft.set(textarea.value());
        })
    };
    let start_run = {
        let draft = draft.clone();
        let error = error.clone();
        let model = model.clone();
        let busy = busy.clone();
        let selected = selected.clone();
        let chats = chats.clone();
        let settings_draft = settings_draft.clone();
        let system_prompt_draft = system_prompt_draft.clone();
        let stream_text = streaming_text.clone();
        let ttft_ms = ttft_ms.clone();
        let decode_tps = decode_tps.clone();
        let run_id_state = run_id.clone();
        let command_state = commands.clone();
        let cancel_requested = cancel_requested.clone();
        let pending_run = pending_run_intent.clone();
        Callback::from(move |intent: RunIntent| {
            let (action, target_message_id, regenerate) = match &intent {
                RunIntent::Send => (RunAction::Send, None, false),
                RunIntent::Edit(id) => (RunAction::EditAndResend, Some(id.clone()), false),
                RunIntent::Regenerate(id) => (RunAction::Regenerate, Some(id.clone()), true),
            };
            let compatible = state::chat_matches_model(
                selected
                    .as_ref()
                    .map(|chat| chat.model_fingerprint.as_str()),
                (*model).as_ref(),
            );
            let model_status = compatible.then(|| (*model).clone()).flatten();
            if !compatible {
                error.set(Some(
                    "This chat belongs to a different model checkpoint. It is read-only; create a new chat to continue.".into(),
                ));
                return;
            }
            if !state::can_start_run(model_status.as_ref(), *busy, &draft, regenerate) {
                return;
            }
            let text = (*draft).clone();
            busy.set(true);
            stream_text.set(Some(String::new()));
            ttft_ms.set(None);
            decode_tps.set(None);
            run_id_state.set(None);
            cancel_requested.set(false);
            error.set(None);
            let selected = selected.clone();
            let chats = chats.clone();
            let settings_draft = (*settings_draft).clone();
            let system_prompt_draft = (*system_prompt_draft).clone();
            let draft = draft.clone();
            let busy = busy.clone();
            let error = error.clone();
            let stream_text = stream_text.clone();
            let ttft_ms = ttft_ms.clone();
            let decode_tps = decode_tps.clone();
            let run_id_state = run_id_state.clone();
            let command_state = command_state.clone();
            let cancel_requested = cancel_requested.clone();
            let pending_run = pending_run.clone();
            let intent = intent.clone();
            spawn_local(async move {
                let mut chat = if let Some(current) = (*selected).clone() {
                    match transport::get_chat(&current.id).await {
                        Ok(chat) => chat,
                        Err(message) => {
                            error.set(Some(message));
                            busy.set(false);
                            return;
                        }
                    }
                } else {
                    match transport::create_chat().await {
                        Ok(chat) => chat,
                        Err(message) => {
                            error.set(Some(message));
                            busy.set(false);
                            return;
                        }
                    }
                };
                if chat.settings != settings_draft || chat.system_prompt != system_prompt_draft {
                    let prompt = (chat.system_prompt != system_prompt_draft)
                        .then_some(system_prompt_draft.as_str());
                    match transport::save_settings(&chat.id, chat.revision, &settings_draft, prompt)
                        .await
                    {
                        Ok(updated) => chat = updated,
                        Err(message) => {
                            error.set(Some(message));
                            busy.set(false);
                            return;
                        }
                    }
                }
                let mut list = (*chats).clone();
                state::replace_chat(&mut list, chat.clone());
                chats.set(list);
                selected.set(Some(chat.clone()));
                let request = RunRequest {
                    request_id: format!(
                        "{:016x}-{:016x}",
                        js_sys::Date::now() as u64,
                        (js_sys::Math::random() * u64::MAX as f64) as u64
                    ),
                    chat_id: chat.id.clone(),
                    expected_revision: chat.revision,
                    action,
                    target_message_id,
                    text: (!regenerate).then_some(text),
                };
                let socket = match transport::open_stream() {
                    Ok(socket) => socket,
                    Err(message) => {
                        error.set(Some(message));
                        busy.set(false);
                        return;
                    }
                };
                let (mut writer, mut reader) = socket.split();
                let (sender, mut outgoing) = futures_channel::mpsc::unbounded();
                let start = match transport::text_message(&StreamCommand::Start { request }) {
                    Ok(message) => message,
                    Err(message) => {
                        error.set(Some(message));
                        busy.set(false);
                        return;
                    }
                };
                if sender.unbounded_send(start).is_err() {
                    error.set(Some("Could not start the local stream.".into()));
                    busy.set(false);
                    return;
                }
                command_state.set(Some(sender.clone()));
                spawn_local(async move {
                    while let Some(message) = outgoing.next().await {
                        if writer.send(message).await.is_err() {
                            break;
                        }
                    }
                });

                let mut expected_sequence = 0u64;
                let mut accepted_run: Option<String> = None;
                let mut terminal_seen = false;
                let mut bad_sequence = false;
                while let Some(frame) = reader.next().await {
                    match frame {
                        Ok(frame) => match transport::parse_stream_event(frame) {
                            Ok(Some(StreamEvent::Accepted { run_id, .. })) => {
                                accepted_run = Some(run_id.clone());
                                run_id_state.set(Some(run_id.clone()));
                                if *cancel_requested {
                                    if let Ok(message) =
                                        transport::text_message(&StreamCommand::Cancel { run_id })
                                    {
                                        let _ = sender.unbounded_send(message);
                                    }
                                }
                                if let Ok(updated) = transport::get_chat(&chat.id).await {
                                    selected.set(Some(updated.clone()));
                                    let mut list = (*chats).clone();
                                    state::replace_chat(&mut list, updated);
                                    chats.set(list);
                                }
                                if !regenerate {
                                    draft.set(String::new());
                                }
                                if matches!(&intent, RunIntent::Edit(_)) {
                                    pending_run.set(None);
                                }
                            }
                            Ok(Some(StreamEvent::Delta {
                                run_id,
                                sequence_start,
                                sequence_end,
                                text,
                            })) => {
                                if accepted_run.as_deref() != Some(run_id.as_str()) {
                                    continue;
                                }
                                if let Some(next) = state::next_sequence(
                                    expected_sequence,
                                    sequence_start,
                                    sequence_end,
                                ) {
                                    expected_sequence = next;
                                    if !bad_sequence {
                                        let mut current =
                                            (*stream_text).clone().unwrap_or_default();
                                        current.push_str(&text);
                                        stream_text.set(Some(current));
                                    }
                                } else {
                                    bad_sequence = true;
                                    error.set(Some("The local stream skipped a response segment; stopping to avoid showing incomplete text.".into()));
                                    if let Ok(message) =
                                        transport::text_message(&StreamCommand::Cancel { run_id })
                                    {
                                        let _ = sender.unbounded_send(message);
                                    }
                                }
                            }
                            Ok(Some(StreamEvent::Stats {
                                run_id,
                                ttft_ms: ttft,
                                decode_tokens_per_second: speed,
                            })) => {
                                if accepted_run.as_deref() == Some(run_id.as_str()) {
                                    ttft_ms.set(ttft);
                                    decode_tps.set(speed);
                                }
                            }
                            Ok(Some(StreamEvent::Terminal {
                                run_id,
                                status,
                                error: run_error,
                                ..
                            })) => {
                                if accepted_run
                                    .as_deref()
                                    .is_some_and(|accepted| accepted != run_id)
                                {
                                    continue;
                                }
                                terminal_seen = true;
                                if let Some(message) = run_error {
                                    error.set(Some(message));
                                } else if matches!(
                                    status,
                                    TurnStatus::Stopped | TurnStatus::Interrupted
                                ) {
                                    error.set(Some("Response stopped. The saved conversation is ready to continue.".into()));
                                } else if status == TurnStatus::Failed {
                                    error.set(Some(
                                        "The response failed. The partial conversation was saved."
                                            .into(),
                                    ));
                                }
                                match transport::get_chat(&chat.id).await {
                                    Ok(updated) => {
                                        selected.set(Some(updated.clone()));
                                        let mut list = (*chats).clone();
                                        state::replace_chat(&mut list, updated);
                                        chats.set(list);
                                    }
                                    Err(message) => error.set(Some(format!(
                                        "Response ended, but chat refresh failed: {message}"
                                    ))),
                                }
                                break;
                            }
                            Ok(Some(StreamEvent::Heartbeat { nonce })) => {
                                if let Ok(message) =
                                    transport::text_message(&StreamCommand::Heartbeat { nonce })
                                {
                                    let _ = sender.unbounded_send(message);
                                }
                            }
                            Ok(Some(StreamEvent::TokenCheckpoint { .. })) => {
                                error.set(Some(
                                    "The server sent an invalid internal checkpoint event.".into(),
                                ));
                            }
                            Ok(None) => {}
                            Err(message) => {
                                error.set(Some(message));
                                break;
                            }
                        },
                        Err(message) => {
                            error.set(Some(format!("Local stream disconnected: {message}")));
                            break;
                        }
                    }
                }
                command_state.set(None);
                run_id_state.set(None);
                busy.set(false);
                if !terminal_seen {
                    stream_text.set(None);
                    match transport::get_chat(&chat.id).await {
                        Ok(updated) => {
                            selected.set(Some(updated.clone()));
                            let mut list = (*chats).clone();
                            state::replace_chat(&mut list, updated);
                            chats.set(list);
                            if error.is_none() {
                                error.set(Some(
                                    "Stream closed. The saved partial response was reloaded."
                                        .into(),
                                ));
                            }
                        }
                        Err(message) => error.set(Some(format!(
                            "Stream closed and chat refresh failed: {message}"
                        ))),
                    }
                } else {
                    stream_text.set(None);
                }
            });
        })
    };

    let on_send = {
        let start_run = start_run.clone();
        let pending_run = pending_run_intent.clone();
        Callback::from(move |_| {
            start_run.emit(pending_run.as_ref().cloned().unwrap_or(RunIntent::Send));
        })
    };

    let on_regenerate_message = {
        let start_run = start_run.clone();
        let busy = busy.clone();
        Callback::from(move |(id, has_later_turns): (String, bool)| {
            if *busy {
                return;
            }
            if has_later_turns {
                let confirmed = web_sys::window()
                    .and_then(|window| {
                        window
                            .confirm_with_message(
                                "Regenerating this response will remove all later turns. Continue?",
                            )
                            .ok()
                    })
                    .unwrap_or(false);
                if !confirmed {
                    return;
                }
            }
            start_run.emit(RunIntent::Regenerate(id));
        })
    };

    let on_stop = {
        let commands = commands.clone();
        let run_id = run_id.clone();
        let cancel_requested = cancel_requested.clone();
        Callback::from(move |_| {
            cancel_requested.set(true);
            if let (Some(sender), Some(run_id)) = (commands.as_ref(), run_id.as_ref()) {
                if let Ok(message) = transport::text_message(&StreamCommand::Cancel {
                    run_id: run_id.clone(),
                }) {
                    let _ = sender.unbounded_send(message);
                }
            }
        })
    };

    let on_settings_change = {
        let settings_draft = settings_draft.clone();
        Callback::from(move |settings| settings_draft.set(settings))
    };
    let on_system_prompt_change = {
        let system_prompt_draft = system_prompt_draft.clone();
        Callback::from(move |prompt| system_prompt_draft.set(prompt))
    };
    let on_settings_save = {
        let selected = selected.clone();
        let chats = chats.clone();
        let saving = saving_settings.clone();
        let error = settings_error.clone();
        let settings_draft = settings_draft.clone();
        let system_prompt_draft = system_prompt_draft.clone();
        Callback::from(move |(settings, prompt): (SamplingSettings, String)| {
            saving.set(true);
            let selected = selected.clone();
            let chats = chats.clone();
            let saving = saving.clone();
            let error = error.clone();
            let settings_draft = settings_draft.clone();
            let system_prompt_draft = system_prompt_draft.clone();
            spawn_local(async move {
                let chat = match (*selected).clone() {
                    Some(chat) => chat,
                    None => match transport::create_chat().await {
                        Ok(chat) => chat,
                        Err(message) => {
                            error.set(Some(message));
                            saving.set(false);
                            return;
                        }
                    },
                };
                let system_prompt = (chat.system_prompt != prompt).then_some(prompt.as_str());
                match transport::save_settings(&chat.id, chat.revision, &settings, system_prompt)
                    .await
                {
                    Ok(updated) => {
                        selected.set(Some(updated.clone()));
                        let mut list = (*chats).clone();
                        state::replace_chat(&mut list, updated);
                        chats.set(list);
                        settings_draft.set(settings);
                        system_prompt_draft.set(prompt);
                        error.set(None);
                    }
                    Err(message) => error.set(Some(message)),
                }
                saving.set(false);
            });
        })
    };
    let title = selected
        .as_ref()
        .map(|chat| chat.title.as_str())
        .unwrap_or("New chat")
        .to_owned();
    let messages: Vec<TranscriptMessage> = selected
        .as_ref()
        .map(|chat| {
            chat.messages
                .iter()
                .map(|message| {
                    let turn_index = chat.turns.iter().position(|turn| match message.role {
                        Role::User => turn.user_message_id == message.id,
                        Role::Assistant => turn.assistant_message_id == message.id,
                    });
                    let turn = turn_index.and_then(|index| chat.turns.get(index));
                    TranscriptMessage {
                        id: message.id.clone(),
                        role: match message.role {
                            Role::User => "user",
                            Role::Assistant => "assistant",
                        }
                        .to_owned(),
                        source: message.content.clone(),
                        status: turn.map(|turn| turn.status),
                        has_later_turns: turn_index
                            .is_some_and(|index| index + 1 < chat.turns.len()),
                    }
                })
                .collect()
        })
        .unwrap_or_default();
    let is_empty = messages.is_empty();
    let model_ready = model
        .as_ref()
        .is_some_and(|status| status.state == ModelState::Ready);
    let chat_compatible = state::chat_matches_model(
        selected
            .as_ref()
            .map(|chat| chat.model_fingerprint.as_str()),
        (*model).as_ref(),
    );

    {
        let command_handle = commands.clone();
        let run = (*run_id).clone();
        use_effect_with(run, move |active_run| {
            let id = active_run.clone();
            let listener = if let Some(id) = id.as_ref() {
                web_sys::window().map(|window| {
                    let sender = command_handle.clone();
                    let id = id.clone();
                    EventListener::new(&window, "pagehide", move |_| {
                        if let Some(sender) = sender.as_ref() {
                            if let Ok(message) = transport::text_message(&StreamCommand::Cancel {
                                run_id: id.clone(),
                            }) {
                                let _ = sender.unbounded_send(message);
                            }
                        }
                    })
                })
            } else {
                None
            };
            move || {
                if let Some(id) = id {
                    if let Some(sender) = command_handle.as_ref() {
                        if let Ok(message) =
                            transport::text_message(&StreamCommand::Cancel { run_id: id })
                        {
                            let _ = sender.unbounded_send(message);
                        }
                    }
                }
                drop(listener);
            }
        });
    }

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
                        ".drawer-open button, .drawer-open textarea, .drawer-open input, .drawer-open a[href]",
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
                    <button class="icon-button desktop-only" aria-label="Collapse sidebar" onclick={toggle_sidebar.clone()}>{icon("panel-left")}</button>
                </div>
                <button class="new-chat-button" onclick={new_chat.clone()}>{icon("plus")}<span>{"New Chat"}</span></button>
                <div class="sidebar-section-heading"><span class="sidebar-label">{"Recents"}</span></div>
                <ChatList
                    chats={(*chats).clone()}
                    selected_id={selected.as_ref().map(|chat| chat.id.clone())}
                    busy={*busy}
                    on_select={select_chat}
                    on_rename={rename_chat.clone()}
                    on_delete={delete_chat}
                />
                <div class="sidebar-bottom">
                    <div class="local-badge"><span class={classes!("status-dot", (!model_ready).then_some("loading-dot"))}></span><span>{format!("{} · {}", model.as_ref().map_or("Local model", |status| status.model_name.as_str()), model.as_ref().map_or("Loading", |status| match status.state { ModelState::Loading => "Loading", ModelState::Ready => "Ready", ModelState::Busy => "Busy", ModelState::Failed => "Unavailable" }))}</span></div>
                </div>
            </aside>

            <section class="main-column">
                <header class="topbar">
                    <div class="topbar-left">
                        <button class="icon-button mobile-only" aria-label="Open chats" onclick={open_chats}>{icon("menu")}</button>
                        if !*sidebar_open { <button class="icon-button desktop-only" aria-label="Show chats" onclick={toggle_sidebar}>{icon("panel-left")}</button> }
                        <span class="topbar-model" title={model.as_ref().map_or_else(|| "Local model".to_owned(), |status| status.model_name.clone())}><span class={classes!("status-dot", (!model_ready).then_some("loading-dot"))}></span><span>{model.as_ref().map_or("Local model", |status| status.model_name.as_str())}</span></span>
                        <span class="topbar-divider" aria-hidden="true"></span>
                        <button class="chat-title" aria-label="Rename conversation" onclick={Callback::from({let rename_chat = rename_chat.clone(); let id = selected.as_ref().map(|chat| chat.id.clone()); move |_| if let Some(id) = &id { rename_chat.emit(id.clone()); }})}><span>{title}</span><span class="chevron">{"⌄"}</span></button>
                    </div>
                    <div class="topbar-right">
                        <button class="sampling-button" aria-label="Open sampling settings" onclick={open_settings}>{icon("sliders")}<span>{"Sampling"}</span></button>
                    </div>
                </header>
                <section class={classes!("conversation", if is_empty { "empty-conversation" } else { "active-conversation" })} aria-label="Conversation">
                    if is_empty {
                        <div class="empty-state"><div class="welcome-mark" aria-hidden="true">{"k"}</div><h1>{"What would you like to work on?"}</h1></div>
                    }
                    if !is_empty { <Transcript messages={messages.clone()} on_edit={on_edit_message} on_regenerate={on_regenerate_message} actions_disabled={*busy || !model_ready || !chat_compatible} streaming_text={(*streaming_text).clone()} /> }
                    <Composer value={(*draft).clone()} on_input={on_input} on_send={on_send} on_stop={on_stop} disabled={!model_ready || !chat_compatible} can_send={chat_compatible && state::can_send((*model).as_ref(), *busy, &draft)} busy={*busy} validation_message={state::message_too_long(&draft).then(|| "Message exceeds the 64 KiB limit".to_owned())} send_label={pending_run_intent.as_ref().is_some_and(|intent| matches!(intent, RunIntent::Edit(_))).then(|| "Resend edited message".to_owned())} />
                    if !chat_compatible { <div class="app-error" role="status">{"This chat belongs to a different model checkpoint. It is read-only; create a new chat to continue."}</div> }
                    else if let Some(message) = &*error { <div class="app-error" role="status">{message.clone()}</div> }
                </section>
            </section>

            <aside class={classes!("settings-panel", matches!(*drawer, Some(Drawer::Settings)).then_some("drawer-open"))} role={matches!(*drawer, Some(Drawer::Settings)).then_some("dialog")} aria-modal={matches!(*drawer, Some(Drawer::Settings)).then_some("true")} aria-label="Sampling settings">
                <div class="settings-header"><div><span class="settings-kicker">{"CONTROLS"}</span><h2>{"Sampling"}</h2></div><button class="icon-button" aria-label="Close settings" onclick={close_drawer}>{icon("close")}</button></div>
                <SettingsPanel
                    settings={selected.as_ref().map_or_else(SamplingSettings::default, |chat| chat.settings.clone())}
                    system_prompt={selected.as_ref().map_or_else(String::new, |chat| chat.system_prompt.clone())}
                    system_prompt_locked={selected.as_ref().is_some_and(|chat| chat.system_prompt_locked)}
                    top_k_limit={model.as_ref().map_or(64, |status| status.top_k_limit)}
                    context_limit={model.as_ref().map_or(32768, |status| status.context_limit)}
                    saving={*saving_settings}
                    disabled={!chat_compatible}
                    error={(*settings_error).clone()}
                    ttft_ms={*ttft_ms}
                    decode_tokens_per_second={*decode_tps}
                    on_change={on_settings_change}
                    on_system_change={on_system_prompt_change}
                    on_save={on_settings_save}
                />
                <div class="settings-footer"><span class="status-dot"></span>{"Changes apply to the next response"}</div>
            </aside>
        </main>
    }
}

async fn perform_navigation(
    action: PendingNavigation,
    chats: UseStateHandle<Vec<ChatRecord>>,
    selected: UseStateHandle<Option<ChatRecord>>,
    error: UseStateHandle<Option<String>>,
    drawer: UseStateHandle<Option<Drawer>>,
    pending_run: UseStateHandle<Option<RunIntent>>,
) {
    match action {
        PendingNavigation::New => match transport::create_chat().await {
            Ok(chat) => {
                let mut list = (*chats).clone();
                state::replace_chat(&mut list, chat.clone());
                chats.set(list);
                selected.set(Some(chat));
                pending_run.set(None);
                error.set(None);
                drawer.set(None);
            }
            Err(message) => error.set(Some(message)),
        },
        PendingNavigation::Select(id) => match transport::get_chat(&id).await {
            Ok(chat) => {
                let mut list = (*chats).clone();
                state::replace_chat(&mut list, chat.clone());
                chats.set(list);
                selected.set(Some(chat));
                pending_run.set(None);
                error.set(None);
                drawer.set(None);
            }
            Err(message) => error.set(Some(message)),
        },
        PendingNavigation::Delete(id) => {
            let current = match transport::get_chat(&id).await {
                Ok(chat) => chat,
                Err(message) => {
                    error.set(Some(message));
                    return;
                }
            };
            match transport::delete_chat(&id, current.revision).await {
                Ok(()) => {
                    error.set(None);
                    let was_selected = selected.as_ref().is_some_and(|chat| chat.id == id);
                    let mut list = (*chats).clone();
                    list.retain(|chat| chat.id != id);
                    chats.set(list.clone());
                    if was_selected {
                        pending_run.set(None);
                        if let Some(next) = list.first() {
                            match transport::get_chat(&next.id).await {
                                Ok(chat) => selected.set(Some(chat)),
                                Err(message) => {
                                    selected.set(None);
                                    error.set(Some(format!(
                                        "Conversation deleted, but the next chat could not load: {message}"
                                    )));
                                }
                            }
                        } else {
                            selected.set(None);
                        }
                    }
                    drawer.set(None);
                }
                Err(message) => {
                    error.set(Some(message));
                    if let Ok(fresh) = transport::get_chat(&id).await {
                        let mut list = (*chats).clone();
                        state::replace_chat(&mut list, fresh.clone());
                        chats.set(list);
                        if selected.as_ref().is_some_and(|chat| chat.id == id) {
                            selected.set(Some(fresh));
                        }
                    }
                }
            }
        }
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
