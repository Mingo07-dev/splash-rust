//! A tokenizer of single bytes and a few special tokens, and a small chat
//! template in the shape of Qwen's: enough to see what the server renders.

use splash_tokenizer::{
    ChatTemplate, PreTokenizer, SpecialTokens, TOKEN_TYPE_CONTROL, TOKEN_TYPE_NORMAL,
    TOKEN_TYPE_USER_DEFINED, Tokenizer,
};

/// Ids from 256 on, in this order; the flag says whether it is a control token.
const ADDED: [(&str, bool); 7] = [
    ("<|endoftext|>", true),
    ("<|im_start|>", true),
    ("<|im_end|>", true),
    ("<think>", false),
    ("</think>", false),
    ("<tool_call>", false),
    ("</tool_call>", false),
];

const TEMPLATE: &str = r#"
{%- if messages[0].content == 'refuse' %}{{ raise_exception('this template refuses') }}{% endif %}
{%- if tools %}<|im_start|>tools
{% for tool in tools %}{{ tool.type }}:{{ tool.function.name }}{{ tool.function.description }};{% endfor %}<|im_end|>
{% endif %}
{%- for message in messages %}<|im_start|>{{ message.role }}
{% if message.reasoning_content %}<think>{{ message.reasoning_content }}</think>{% endif %}
{{- message.content }}
{%- for call in message.tool_calls or [] %}<tool_call>{{ call.function.name }}
{%- for key, value in call.function.arguments|items %} {{ key }}={{ value }}{% endfor %}</tool_call>
{%- endfor %}<|im_end|>
{% endfor %}
{%- if add_generation_prompt %}<|im_start|>assistant
{% if reasoning_effort is defined %}[effort {{ reasoning_effort }}]{% endif %}
{%- if preserve_thinking is defined %}[preserve {{ preserve_thinking }}]{% endif %}
{%- if enable_thinking is defined and enable_thinking is false %}<think></think>
{%- else %}<think>{% endif %}
{%- endif %}"#;

pub fn tokenizer() -> Tokenizer {
    // GPT-2's printable stand-in for each byte.
    let mut moved = 0;
    let mut tokens: Vec<String> = (0..=255u32)
        .map(|byte| {
            let kept = matches!(byte, 33..=126 | 161..=172 | 174..=255);
            let shown = if kept {
                byte
            } else {
                moved += 1;
                255 + moved
            };
            char::from_u32(shown).expect("below the surrogates").into()
        })
        .collect();
    let mut types = vec![TOKEN_TYPE_NORMAL; tokens.len()];
    for (text, control) in ADDED {
        tokens.push(text.to_owned());
        types.push(if control {
            TOKEN_TYPE_CONTROL
        } else {
            TOKEN_TYPE_USER_DEFINED
        });
    }
    let special = SpecialTokens {
        eos: 256,
        pad: None,
        bos: None,
        adds_bos: false,
    };
    Tokenizer::new(PreTokenizer::Qwen4, tokens, types, &[], special).expect("a valid vocabulary")
}

pub fn template() -> ChatTemplate {
    ChatTemplate::new(TEMPLATE).expect("a valid template")
}
