//! For each family a tokenizer of single bytes and a few special tokens, and a
//! small chat template in the shape of its own: enough to see what the server
//! renders.

#![allow(dead_code, reason = "each test file uses a part of this")]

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

/// As `ADDED`, of Muse Glimmer.
const GLIMMER_ADDED: [(&str, bool); 6] = [
    ("<|begin_of_text|>", true),
    ("<|end_of_text|>", true),
    ("<|eom|>", true),
    ("<|eot|>", true),
    ("<|start|>", true),
    ("<|message|>", true),
];

/// Breaks up the tags in a client's text, as Muse Glimmer's own does.
const GLIMMER_TEMPLATE: &str = r#"
{%- macro own(text) %}{{ text | replace('<|', '< |') | replace('<image>', '< image>') }}{% endmacro %}
{%- set effort = reasoning_effort | default('xhigh', true) %}
{%- if effort not in ['low', 'medium', 'high', 'xhigh'] %}{{ raise_exception('unknown effort ' ~ effort) }}{% endif %}
{%- if messages[0].role == 'system' %}{% set said, messages = own(messages[0].content), messages[1:] %}{% endif -%}
<|begin_of_text|><|start|>system<|message|>{{ said }}[effort {{ effort }}]
{%- for tool in tools or [] %}[{{ tool.function.name }}{{ own(tool.function.description) }}]{% endfor %}<|eot|>
{%- for message in messages %}
{%- if message.role == 'assistant' %}
{%- set calls = message.tool_calls or [] %}
{%- if message.reasoning_content %}<|start|>assistant to=self<|message|>{{ own(message.reasoning_content) }}<|eom|>{% endif %}
{%- if message.content and calls %}<|start|>assistant to=commentary<|message|>{{ own(message.content) }}<|eom|>
{%- elif message.content %}<|start|>assistant to=user<|message|>{{ own(message.content) }}<|eot|>{% endif %}
{%- for call in calls %}<|start|>assistant to={{ own(call.function.name) }}<|message|>
{%- for key, value in call.function.arguments|items %} {{ own(key) }}={{ own(value) }}{% endfor %}
{%- if loop.last %}<|eot|>{% else %}<|eom|>{% endif %}{% endfor %}
{%- elif message.role == 'tool' %}<|start|>tool {{ message.tool_call_id or raise_exception('no tool') }}<|message|>{{ own(message.content) }}<|eot|>
{%- else %}<|start|>{{ message.role }}<|message|>{{ own(message.content) }}<|eot|>{% endif %}
{%- endfor %}
{%- if add_generation_prompt %}<|start|>assistant{% endif %}"#;

pub fn tokenizer() -> Tokenizer {
    let special = SpecialTokens {
        eos: 256,
        pad: None,
        bos: None,
        adds_bos: false,
    };
    of_bytes(PreTokenizer::Qwen4, &ADDED, special)
}

pub fn glimmer_tokenizer() -> Tokenizer {
    let special = SpecialTokens {
        eos: 257,
        pad: None,
        bos: Some(256),
        adds_bos: true,
    };
    of_bytes(PreTokenizer::Inkling2, &GLIMMER_ADDED, special)
}

fn of_bytes(split: PreTokenizer, added: &[(&str, bool)], special: SpecialTokens) -> Tokenizer {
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
    for &(text, control) in added {
        tokens.push(text.to_owned());
        types.push(if control {
            TOKEN_TYPE_CONTROL
        } else {
            TOKEN_TYPE_USER_DEFINED
        });
    }
    Tokenizer::new(split, tokens, types, &[], special).expect("a valid vocabulary")
}

pub fn template() -> ChatTemplate {
    ChatTemplate::new(TEMPLATE).expect("a valid template")
}

pub fn glimmer_template() -> ChatTemplate {
    ChatTemplate::new(GLIMMER_TEMPLATE).expect("a valid template")
}
