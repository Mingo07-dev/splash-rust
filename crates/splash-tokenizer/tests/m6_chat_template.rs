//! Renders the Qwen4 chat template of a real GGUF file.
//!
//! Expected strings are worked out from the M6 template by hand; step 7 checks
//! them against splash-m1's `/apply_template`.
//!
//! Run with:
//! SPLASH_RUST_M6_GGUF=<path> cargo test -p splash-tokenizer --test m6_chat_template -- --ignored

use std::path::PathBuf;

use serde_json::{Value, json};
use splash_tokenizer::{ChatTemplate, RenderOptions};

/// Opens the GGUF file named by `SPLASH_RUST_M6_GGUF` and builds its chat template.
fn template() -> ChatTemplate {
    let path = std::env::var_os("SPLASH_RUST_M6_GGUF")
        .unwrap_or_else(|| panic!("SPLASH_RUST_M6_GGUF must point to a Qwen4 GGUF file"));
    let file = splash_gguf::GgufFile::open(PathBuf::from(path)).expect("the GGUF file must open");
    ChatTemplate::from_metadata(&file.header().metadata).expect("the template must compile")
}

/// Options with a generation prompt and the given template variables.
fn options(tools: Option<Value>, kwargs: Value) -> RenderOptions {
    let Value::Object(kwargs) = kwargs else {
        panic!("kwargs must be a JSON object")
    };
    RenderOptions {
        add_generation_prompt: true,
        tools,
        kwargs,
    }
}

/// One user turn with thinking off.
#[test]
#[ignore = "needs a Qwen4 GGUF file: set SPLASH_RUST_M6_GGUF"]
fn user_turn_without_thinking() {
    let messages = json!([{"role": "user", "content": "Ciao"}]);
    let prompt = template()
        .render(&messages, &options(None, json!({"enable_thinking": false})))
        .unwrap();
    assert_eq!(
        prompt,
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n\
         <|im_start|>user\nCiao<|im_end|>\n\
         <|im_start|>assistant\n<think></think>"
    );
}

/// A system message, an earlier assistant turn with reasoning, default effort.
#[test]
#[ignore = "needs a Qwen4 GGUF file: set SPLASH_RUST_M6_GGUF"]
fn conversation_keeps_reasoning() {
    let messages = json!([
        {"role": "system", "content": "Sei utile."},
        {"role": "user", "content": "Ciao"},
        {"role": "assistant", "content": "Salve!", "reasoning_content": "Saluto."},
        {"role": "user", "content": "Come stai?"}
    ]);
    let prompt = template()
        .render(&messages, &options(None, json!({})))
        .unwrap();
    assert_eq!(
        prompt,
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n\
         <|im_start|>system\nSei utile.<|im_end|>\n\
         <|im_start|>user\nCiao<|im_end|>\n\
         <|im_start|>assistant\n<think>Saluto.</think>Salve!<|im_end|>\n\
         <|im_start|>user\nCome stai?<|im_end|>\n\
         <|im_start|>assistant\n<think>"
    );
}

/// Tool schema, a tool call and its result.
#[test]
#[ignore = "needs a Qwen4 GGUF file: set SPLASH_RUST_M6_GGUF"]
fn tool_call_round() {
    let tools = json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Meteo",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        }
    }]);
    let messages = json!([
        {"role": "user", "content": "Che tempo fa a Roma?"},
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "c1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": {"city": "Roma"}}
        }]},
        {"role": "tool", "tool_call_id": "c1", "content": "22°C"}
    ]);
    let prompt = template()
        .render(
            &messages,
            &options(Some(tools), json!({"enable_thinking": false})),
        )
        .unwrap();
    assert_eq!(
        prompt,
        "<|im_start|>system\nReasoning effort is set to off.\n\n# Tools\n\n\
         You may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n\
         {\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Meteo\", \
         \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \
         \"required\": [\"city\"]}}}\n</tools>\n\n\
         If you choose to call a function, use exactly this format:\n\
         <tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n\
         </parameter>\n</function>\n</tool_call><|im_end|>\n\
         <|im_start|>user\nChe tempo fa a Roma?<|im_end|>\n\
         <|im_start|>assistant\n<think></think><tool_call>\n<function=get_weather>\n\
         <parameter=city>\nRoma\n</parameter>\n</function>\n</tool_call><|im_end|>\n\
         <|im_start|>tool\n22°C\n<|im_end|>\n\
         <|im_start|>assistant\n<think></think>"
    );
}

/// The template's own checks reach the caller as render errors.
#[test]
#[ignore = "needs a Qwen4 GGUF file: set SPLASH_RUST_M6_GGUF"]
fn conflicting_thinking_settings_are_rejected() {
    let messages = json!([{"role": "user", "content": "Ciao"}]);
    let err = template()
        .render(
            &messages,
            &options(
                None,
                json!({"enable_thinking": true, "reasoning_effort": "off"}),
            ),
        )
        .unwrap_err();
    assert!(
        err.to_string().contains("Conflicting thinking settings"),
        "{err}"
    );
}
