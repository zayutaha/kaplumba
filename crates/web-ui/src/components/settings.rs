use crate::state::validate_sampling;
use kaplumba_chat_protocol::SamplingSettings;
use web_sys::{HtmlInputElement, HtmlTextAreaElement, InputEvent};
use yew::prelude::*;

#[derive(Properties, PartialEq)]
pub struct SettingsProps {
    pub settings: SamplingSettings,
    pub system_prompt: String,
    pub system_prompt_locked: bool,
    pub top_k_limit: u32,
    pub context_limit: u32,
    pub saving: bool,
    pub disabled: bool,
    pub error: Option<String>,
    pub ttft_ms: Option<f64>,
    pub decode_tokens_per_second: Option<f64>,
    pub on_change: Callback<SamplingSettings>,
    pub on_system_change: Callback<String>,
    pub on_save: Callback<(SamplingSettings, String)>,
}

#[function_component(SettingsPanel)]
pub fn settings_panel(props: &SettingsProps) -> Html {
    let settings = use_state(|| props.settings.clone());
    let system_prompt = use_state(|| props.system_prompt.clone());
    {
        let settings = settings.clone();
        let system_prompt = system_prompt.clone();
        let incoming = (props.settings.clone(), props.system_prompt.clone());
        use_effect_with(incoming, move |(settings_in, prompt_in)| {
            settings.set(settings_in.clone());
            system_prompt.set(prompt_in.clone());
            || ()
        });
    }

    let set_float = |update: fn(&mut SamplingSettings, f32)| {
        let state = settings.clone();
        let on_change = props.on_change.clone();
        Callback::from(move |event: InputEvent| {
            let input: HtmlInputElement = event.target_unchecked_into();
            if let Ok(value) = input.value().parse::<f32>() {
                let mut next = (*state).clone();
                update(&mut next, value);
                state.set(next.clone());
                on_change.emit(next);
            }
        })
    };
    let set_integer = |update: fn(&mut SamplingSettings, u32)| {
        let state = settings.clone();
        let on_change = props.on_change.clone();
        Callback::from(move |event: InputEvent| {
            let input: HtmlInputElement = event.target_unchecked_into();
            if let Ok(value) = input.value().parse::<u32>() {
                let mut next = (*state).clone();
                update(&mut next, value);
                state.set(next.clone());
                on_change.emit(next);
            }
        })
    };
    let seed_state = settings.clone();
    let seed_change = props.on_change.clone();
    let seed_input = Callback::from(move |event: InputEvent| {
        let input: HtmlInputElement = event.target_unchecked_into();
        let mut next = (*seed_state).clone();
        next.seed = (!input.value().is_empty()).then(|| input.value());
        seed_state.set(next.clone());
        seed_change.emit(next);
    });
    let prompt_state = system_prompt.clone();
    let prompt_change = props.on_system_change.clone();
    let prompt_input = Callback::from(move |event: InputEvent| {
        let input: HtmlTextAreaElement = event.target_unchecked_into();
        let value = input.value();
        prompt_state.set(value.clone());
        prompt_change.emit(value);
    });
    let save = {
        let on_save = props.on_save.clone();
        let settings = settings.clone();
        let system_prompt = system_prompt.clone();
        Callback::from(move |_| on_save.emit(((*settings).clone(), (*system_prompt).clone())))
    };
    let reset = {
        let on_save = props.on_save.clone();
        let system_prompt = system_prompt.clone();
        Callback::from(move |_| {
            on_save.emit((SamplingSettings::default(), (*system_prompt).clone()))
        })
    };
    let validation = validate_sampling(
        &settings,
        props.top_k_limit.max(1),
        props.context_limit.max(1),
    );
    let changed = *settings != props.settings || *system_prompt != props.system_prompt;
    let seed_valid = settings.seed_u64().is_ok();

    html! {
        <div class="sampling-form">
            <div class="settings-heading"><span class="settings-kicker">{"GENERATION"}</span><p>{"These values are saved per chat and snapshotted when a response starts."}</p></div>
            <RangeControl label="Temperature" value={settings.temperature} min={0.0} max={2.0} step={0.01} display={format!("{:.2}", settings.temperature)} disabled={props.disabled} on_input={set_float(|settings, value| settings.temperature = value)} />
            <RangeControl label="Top-p" value={settings.top_p} min={0.01} max={1.0} step={0.01} display={format!("{:.2}", settings.top_p)} disabled={props.disabled} on_input={set_float(|settings, value| settings.top_p = value)} />
            <RangeControl label="Top-k" value={settings.top_k as f32} min={1.0} max={props.top_k_limit.max(1) as f32} step={1.0} display={settings.top_k.to_string()} disabled={props.disabled} on_input={set_integer(|settings, value| settings.top_k = value)} />
            <RangeControl label="Min-p" value={settings.min_p} min={0.0} max={1.0} step={0.01} display={format!("{:.2}", settings.min_p)} disabled={props.disabled} on_input={set_float(|settings, value| settings.min_p = value)} />
            <RangeControl label="Repetition penalty" value={settings.repetition_penalty} min={1.0} max={2.0} step={0.01} display={format!("{:.2}", settings.repetition_penalty)} disabled={props.disabled} on_input={set_float(|settings, value| settings.repetition_penalty = value)} />
            <RangeControl label="Max new tokens" value={settings.max_new_tokens as f32} min={1.0} max={props.context_limit.max(1) as f32} step={1.0} display={settings.max_new_tokens.to_string()} disabled={props.disabled} on_input={set_integer(|settings, value| settings.max_new_tokens = value)} />
            <label class="setting-control"><span class="setting-label">{"Seed"}<small>{"blank = random each response"}</small></span><input aria-label="Seed" type="text" inputmode="numeric" value={settings.seed.clone().unwrap_or_default()} oninput={seed_input} placeholder="Random" disabled={props.disabled} /></label>
            if !seed_valid || validation.is_err() { <p class="setting-error" role="status">{validation.as_ref().err().map_or("Seed must be a decimal u64".to_owned(), |error| error.to_string())}</p> }
            <label class="system-prompt-control"><span class="setting-label">{"System prompt"}<small>{if props.system_prompt_locked { "Locked after the first message" } else { "Optional instructions for this chat" }}</small></span><textarea aria-label="System prompt" rows="5" value={(*system_prompt).clone()} oninput={prompt_input} disabled={props.disabled || props.system_prompt_locked} /></label>
            <div class="settings-actions"><button class="reset-settings" onclick={reset} disabled={props.saving || props.disabled}>{"Reset sampling"}</button><button class="save-settings" onclick={save} disabled={props.saving || props.disabled || !changed || validation.is_err() || !seed_valid}>{if props.saving { "Saving…" } else { "Save changes" }}</button></div>
            if let Some(error) = &props.error { <p class="setting-error" role="status">{error.clone()}</p> }
            <div class="metrics-row"><span>{"TTFT"}<strong>{props.ttft_ms.map_or("—".into(), |value| format!("{value:.0} ms"))}</strong></span><span>{"Decode"}<strong>{props.decode_tokens_per_second.map_or("—".into(), |value| format!("{value:.1} tok/s"))}</strong></span></div>
        </div>
    }
}

#[derive(Properties, PartialEq)]
struct RangeControlProps {
    label: String,
    value: f32,
    min: f32,
    max: f32,
    step: f32,
    display: String,
    on_input: Callback<InputEvent>,
    disabled: bool,
}

#[function_component(RangeControl)]
fn range_control(props: &RangeControlProps) -> Html {
    html! {
        <label class="setting-control range-control">
            <span class="setting-label">{props.label.clone()}<strong>{props.display.clone()}</strong></span>
            <input aria-label={props.label.clone()} type="range" min={props.min.to_string()} max={props.max.to_string()} step={props.step.to_string()} value={props.value.to_string()} oninput={props.on_input.clone()} disabled={props.disabled} />
        </label>
    }
}
