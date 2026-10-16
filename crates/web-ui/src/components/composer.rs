use crate::state::should_submit_enter;
use web_sys::KeyboardEvent;
use yew::prelude::*;

#[derive(Properties, PartialEq)]
pub struct ComposerProps {
    pub value: String,
    pub on_input: Callback<InputEvent>,
    pub on_send: Callback<()>,
    pub on_stop: Callback<()>,
    pub disabled: bool,
    pub can_send: bool,
    pub busy: bool,
    pub validation_message: Option<String>,
    pub send_label: Option<String>,
}

#[function_component(Composer)]
pub fn composer(props: &ComposerProps) -> Html {
    let on_input = {
        let on_input = props.on_input.clone();
        Callback::from(move |event: InputEvent| {
            let textarea: web_sys::HtmlTextAreaElement = event.target_unchecked_into();
            let _ = textarea.set_attribute("style", "height: auto");
            let _ = textarea.set_attribute(
                "style",
                &format!("height: {}px", textarea.scroll_height().clamp(43, 180)),
            );
            on_input.emit(event);
        })
    };
    let on_keydown = {
        let on_send = props.on_send.clone();
        Callback::from(move |event: KeyboardEvent| {
            if should_submit_enter(
                &event.key(),
                event.shift_key(),
                event.is_composing(),
                event.key_code(),
            ) {
                event.prevent_default();
                on_send.emit(());
            }
        })
    };
    let send = {
        let on_send = props.on_send.clone();
        Callback::from(move |_| on_send.emit(()))
    };
    let stop = {
        let on_stop = props.on_stop.clone();
        Callback::from(move |_| on_stop.emit(()))
    };
    html! {
        <div class="composer-wrap">
            <div class="composer">
                <textarea
                    aria-label="Message"
                    placeholder={if props.disabled { "Model is not ready yet" } else { "Message Kaplumba…" }}
                    rows="1"
                    value={props.value.clone()}
                    oninput={on_input}
                    onkeydown={on_keydown}
                    disabled={props.disabled}
                />
                <div class="composer-toolbar">
                    <div class={classes!("composer-hint", props.validation_message.as_ref().map(|_| "composer-error"))} role={props.validation_message.as_ref().map(|_| "alert")}>
                        {props.validation_message.clone().or_else(|| props.send_label.as_ref().map(|_| "Editing an earlier message · Send to replace this turn".to_owned())).unwrap_or_else(|| "Enter to send · Shift + Enter for a new line".into())}
                    </div>
                    <div class="composer-actions">
                        if props.busy {
                            <button class="stop-button" aria-label="Stop response" onclick={stop}>{"Stop"}</button>
                        } else {
                            <button class="send-button" aria-label={props.send_label.clone().unwrap_or_else(|| "Send message".into())} onclick={send} disabled={!props.can_send}>{icon_arrow()}</button>
                        }
                    </div>
                </div>
            </div>
            <div class="privacy-note">{"Local model · Your chats stay on this device"}</div>
        </div>
    }
}

fn icon_arrow() -> Html {
    html! { <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false"><path d="M12 19V5m-7 7 7-7 7 7" /></svg> }
}
