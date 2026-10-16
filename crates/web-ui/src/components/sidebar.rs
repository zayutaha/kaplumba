use kaplumba_chat_protocol::ChatRecord;
use yew::prelude::*;

#[derive(Properties, PartialEq)]
pub struct ChatListProps {
    pub chats: Vec<ChatRecord>,
    pub selected_id: Option<String>,
    pub busy: bool,
    pub on_select: Callback<String>,
    pub on_rename: Callback<String>,
    pub on_delete: Callback<String>,
}

#[function_component(ChatList)]
pub fn chat_list(props: &ChatListProps) -> Html {
    html! {
        <nav class="chat-list" aria-label="Recent conversations">
            if props.chats.is_empty() {
                <div class="chat-empty">{"Your conversations will appear here."}</div>
            } else {
                {for props.chats.iter().map(|chat| {
                    let id = chat.id.clone();
                    let rename_id = id.clone();
                    let delete_id = id.clone();
                    let title = chat.title.clone();
                    let select = props.on_select.clone();
                    let rename = props.on_rename.clone();
                    let delete = props.on_delete.clone();
                    let active = props.selected_id.as_deref() == Some(chat.id.as_str());
                    html! {
                        <div class={classes!("chat-row", active.then_some("selected"))}>
                            <button class="chat-item" onclick={Callback::from(move |_| select.emit(id.clone()))}>
                                <span class="chat-bullet">{"◦"}</span><span class="chat-name">{chat.title.clone()}</span>
                            </button>
                            <div class="chat-row-actions">
                                <button class="icon-button" aria-label={format!("Rename {title}")} disabled={props.busy} onclick={Callback::from(move |_| rename.emit(rename_id.clone()))}>{"···"}</button>
                                <button class="icon-button chat-delete" aria-label={format!("Delete {title}")} onclick={Callback::from(move |_| delete.emit(delete_id.clone()))}>{"×"}</button>
                            </div>
                        </div>
                    }
                })}
            }
        </nav>
    }
}
