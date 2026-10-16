use crate::markdown::Markdown;
use kaplumba_chat_protocol::TurnStatus;
use yew::prelude::*;

fn should_follow_bottom(scroll_height: i32, client_height: i32, scroll_top: i32) -> bool {
    scroll_height - client_height - scroll_top < 120
}

#[derive(Properties, PartialEq)]
pub struct MessageViewProps {
    pub message_id: String,
    pub role: String,
    pub source: String,
    pub status: Option<TurnStatus>,
    pub has_later_turns: bool,
    pub on_edit: Callback<(String, String, bool)>,
    pub on_regenerate: Callback<(String, bool)>,
    pub actions_disabled: bool,
    #[prop_or(false)]
    pub streaming: bool,
}

#[function_component(MessageView)]
pub fn message_view(props: &MessageViewProps) -> Html {
    let copy_result = use_state(|| None::<bool>);
    let source = props.source.clone();
    let copy_state = copy_result.clone();
    let on_copy = Callback::from(move |_| {
        let value = source.clone();
        let copy_state = copy_state.clone();
        wasm_bindgen_futures::spawn_local(async move {
            let result = if let Some(window) = web_sys::window() {
                wasm_bindgen_futures::JsFuture::from(
                    window.navigator().clipboard().write_text(&value),
                )
                .await
                .is_ok()
            } else {
                false
            };
            copy_state.set(Some(result));
        });
    });
    let user = props.role == "user";
    let edit = {
        let callback = props.on_edit.clone();
        let id = props.message_id.clone();
        let source = props.source.clone();
        let later = props.has_later_turns;
        Callback::from(move |_| callback.emit((id.clone(), source.clone(), later)))
    };
    let regenerate = {
        let callback = props.on_regenerate.clone();
        let id = props.message_id.clone();
        let later = props.has_later_turns;
        Callback::from(move |_| callback.emit((id.clone(), later)))
    };
    let rendered = use_memo(props.source.clone(), |source| {
        html! { <Markdown source={source.clone()} /> }
    });
    html! {
        <article class={classes!("message", if user { "user-message" } else { "assistant-message" }, props.streaming.then_some("streaming-message"))}>
            <div class="message-content">
                if user { <div class="user-bubble">{(*rendered).clone()}</div> }
                else { {(*rendered).clone()} }
            </div>
            <div class="message-actions">
                <button class="message-action" aria-label="Copy message" onclick={on_copy}>{if *copy_result == Some(true) { "Copied" } else { "Copy" }}</button>
                if let Some(status) = props.status {
                    if status == TurnStatus::Stopped { <span class="turn-status">{"Stopped"}</span> }
                    else if status == TurnStatus::Interrupted { <span class="turn-status">{"Interrupted"}</span> }
                    else if status == TurnStatus::Failed { <span class="turn-status">{"Failed"}</span> }
                }
                if user && !props.streaming {
                    <button class="message-action" aria-label="Edit message" disabled={props.actions_disabled} onclick={edit}>{"Edit"}</button>
                } else if !props.streaming {
                    <button class="message-action" aria-label="Regenerate response" disabled={props.actions_disabled} onclick={regenerate}>{"Regenerate"}</button>
                }
                if *copy_result == Some(false) { <span class="copy-error" role="status">{"Clipboard unavailable"}</span> }
            </div>
        </article>
    }
}

#[derive(Properties, PartialEq)]
pub struct TranscriptProps {
    pub messages: Vec<TranscriptMessage>,
    pub on_edit: Callback<(String, String, bool)>,
    pub on_regenerate: Callback<(String, bool)>,
    pub actions_disabled: bool,
    #[prop_or_default]
    pub streaming_text: Option<String>,
}

#[derive(Clone, PartialEq)]
pub struct TranscriptMessage {
    pub id: String,
    pub role: String,
    pub source: String,
    pub has_later_turns: bool,
    pub status: Option<TurnStatus>,
}

#[function_component(Transcript)]
pub fn transcript(props: &TranscriptProps) -> Html {
    let transcript_ref = use_node_ref();
    let near_bottom = use_state(|| true);
    let marker = (props.messages.last().cloned(), props.streaming_text.clone());
    {
        let transcript_ref = transcript_ref.clone();
        let near_bottom = near_bottom.clone();
        use_effect_with(marker, move |_| {
            if *near_bottom {
                if let Some(element) = transcript_ref.cast::<web_sys::HtmlElement>() {
                    element.set_scroll_top(element.scroll_height());
                }
            }
            || ()
        });
    }
    let on_scroll = {
        let transcript_ref = transcript_ref.clone();
        let near_bottom = near_bottom.clone();
        Callback::from(move |_| {
            if let Some(element) = transcript_ref.cast::<web_sys::HtmlElement>() {
                near_bottom.set(should_follow_bottom(
                    element.scroll_height(),
                    element.client_height(),
                    element.scroll_top(),
                ));
            }
        })
    };
    let jump = {
        let transcript_ref = transcript_ref.clone();
        let near_bottom = near_bottom.clone();
        Callback::from(move |_| {
            if let Some(element) = transcript_ref.cast::<web_sys::HtmlElement>() {
                element.set_scroll_top(element.scroll_height());
                near_bottom.set(true);
            }
        })
    };
    html! {
        <div class="transcript-scroll" ref={transcript_ref} onscroll={on_scroll}>
          <div class="transcript">
            {for props.messages.iter().map(|message| html! { <MessageView message_id={message.id.clone()} role={message.role.clone()} source={message.source.clone()} status={message.status} has_later_turns={message.has_later_turns} on_edit={props.on_edit.clone()} on_regenerate={props.on_regenerate.clone()} actions_disabled={props.actions_disabled} /> })}
            if let Some(text) = &props.streaming_text {
                <MessageView message_id="streaming" role="assistant" source={text.clone()} status={None} has_later_turns={false} on_edit={props.on_edit.clone()} on_regenerate={props.on_regenerate.clone()} actions_disabled={true} streaming={true} />
            }
          </div>
          if !*near_bottom { <button class="jump-latest" onclick={jump}>{"↓ Latest response"}</button> }
        </div>
    }
}

#[cfg(test)]
mod tests {
    use super::should_follow_bottom;

    #[test]
    fn follows_near_bottom_but_preserves_manual_read_position() {
        assert!(should_follow_bottom(1000, 600, 281));
        assert!(!should_follow_bottom(1000, 600, 280));
        assert!(!should_follow_bottom(1000, 600, 100));
    }
}
