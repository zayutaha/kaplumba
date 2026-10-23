use kaplumba_engine::qwen38::config::{
    Qwen38Config, Qwen38ConfigError, QwenActivationDType, QwenLayerType,
};

const PINNED_CONFIG: &[u8] = include_bytes!("fixtures/qwen38_config.json");

fn fixture_value() -> serde_json::Value {
    serde_json::from_slice(PINNED_CONFIG).expect("pinned fixture JSON")
}

fn parse_value(value: &serde_json::Value) -> Result<Qwen38Config, Qwen38ConfigError> {
    Qwen38Config::from_json(&serde_json::to_vec(value).expect("serialize test config"))
}

#[test]
fn accepts_the_pinned_qwen38_config_and_keeps_average_bits_as_metadata() {
    let config = Qwen38Config::from_json(PINNED_CONFIG).expect("pinned Qwen config");
    assert_eq!(config.hidden_size, 2560);
    assert_eq!(config.activation_dtype, QwenActivationDType::BFloat16);
    assert_eq!(config.hc_count, 4);
    assert_eq!(config.hc_lowrank, 320);
    assert_eq!(config.num_hidden_layers, 48);
    assert_eq!(
        config
            .layer_types
            .iter()
            .filter(|kind| **kind == QwenLayerType::LinearAttention)
            .count(),
        36
    );
    assert_eq!(
        config
            .layer_types
            .iter()
            .filter(|kind| **kind == QwenLayerType::FullAttention)
            .count(),
        12
    );
    assert_eq!(config.vocab_size, 248_320);
    assert_eq!(config.num_experts, 512);
    assert_eq!(config.num_experts_per_tok, 10);
    assert_eq!(config.mtp_layer_types, [QwenLayerType::FullAttention]);
    assert_eq!(config.quantization_average_bits, 2.05);
    assert_eq!(config.quantization_head_bits, 4);
    assert_eq!(config.quantization_codebook, "mul1");
}

#[test]
fn rejects_unimplemented_activation_dtypes() {
    let mut config = fixture_value();
    config["text_config"]["dtype"] = "float8_e4m3fn".into();
    assert!(matches!(
        parse_value(&config),
        Err(Qwen38ConfigError::Invalid(message)) if message.contains("activation dtype")
    ));
}

#[test]
fn rejects_gemma_and_other_model_architectures_at_the_backend_boundary() {
    assert!(matches!(
        Qwen38Config::from_json(br#"{"model_type":"gemma4"}"#),
        Err(Qwen38ConfigError::UnsupportedModelType(model)) if model == "gemma4"
    ));

    let mut config = fixture_value();
    config["model_type"] = "gemma4".into();
    assert!(matches!(
        parse_value(&config),
        Err(Qwen38ConfigError::UnsupportedModelType(model)) if model == "gemma4"
    ));

    let mut config = fixture_value();
    config["architectures"] = serde_json::json!(["OtherForConditionalGeneration"]);
    assert!(matches!(
        parse_value(&config),
        Err(Qwen38ConfigError::UnsupportedArchitecture(_))
    ));
}

#[test]
fn rejects_wrong_text_type_missing_fields_and_unknown_layer_types() {
    let mut config = fixture_value();
    config["text_config"]["model_type"] = "qwen3_text".into();
    assert!(matches!(
        parse_value(&config),
        Err(Qwen38ConfigError::Invalid(_))
    ));

    let mut config = fixture_value();
    config["text_config"]
        .as_object_mut()
        .unwrap()
        .remove("hc_count");
    assert!(matches!(
        parse_value(&config),
        Err(Qwen38ConfigError::Json(_))
    ));

    let mut config = fixture_value();
    config["text_config"]["layer_types"][0] = "unknown_attention".into();
    assert!(matches!(
        parse_value(&config),
        Err(Qwen38ConfigError::Invalid(message)) if message.contains("unsupported layer type")
    ));
}

#[test]
fn rejects_mismatched_layer_order_geometry_tokens_and_mtp_layout() {
    let mut config = fixture_value();
    config["text_config"]["layer_types"][0] = "full_attention".into();
    assert!(matches!(
        parse_value(&config),
        Err(Qwen38ConfigError::Invalid(_))
    ));

    let mut config = fixture_value();
    config["text_config"]["hc_count"] = 3.into();
    assert!(matches!(
        parse_value(&config),
        Err(Qwen38ConfigError::Invalid(_))
    ));

    let mut config = fixture_value();
    config["text_config"]["eos_token_id"] = 300000.into();
    assert!(matches!(
        parse_value(&config),
        Err(Qwen38ConfigError::Invalid(_))
    ));

    let mut config = fixture_value();
    config["text_config"]["mtp"]["hybrid"] = false.into();
    assert!(matches!(
        parse_value(&config),
        Err(Qwen38ConfigError::Invalid(_))
    ));
}

#[test]
fn rejects_incompatible_quantization_summary_without_using_it_as_tensor_rates() {
    let mut config = fixture_value();
    config["quantization_config"]["codebook"] = "mcg".into();
    assert!(matches!(
        parse_value(&config),
        Err(Qwen38ConfigError::Invalid(_))
    ));

    let mut config = fixture_value();
    config["quantization_config"]["head_bits"] = 8.into();
    assert!(matches!(
        parse_value(&config),
        Err(Qwen38ConfigError::Invalid(_))
    ));
}
