//! Which of the offered tools the model may call.

use serde_json::{Map, Value, json};

use super::{flag, given};
use crate::error::ApiError;
use crate::output::Tool;

/// The tools whose calls are read from the answer: those offered, or none.
/// What needs a grammar to hold the model to it is refused. Their shape is
/// the renderer's to check, which refuses a tool without a name.
pub(crate) fn callable_tools(body: &Map<String, Value>) -> Result<Vec<Tool>, ApiError> {
    let parallel = flag(body, "parallel_tool_calls")?.unwrap_or(true);
    let choice = given(body, "tool_choice");
    let tools = given(body, "tools").map(|tools| tools.as_array().map_or(&[][..], Vec::as_slice));
    let free = choice.is_none_or(|choice| choice == "none" || choice == "auto");
    match tools {
        None if !free => return Err(ApiError::invalid("tool_choice requires tools")),
        Some([]) if !free => {
            return Err(ApiError::invalid("tool_choice requires at least one tool"));
        }
        None | Some([]) => return Ok(Vec::new()),
        // They stay in the prompt.
        Some(_) if choice.is_some_and(|choice| choice == "none") => return Ok(Vec::new()),
        Some(_) => {}
    }
    let functions: Vec<&Value> = tools
        .iter()
        .copied()
        .flatten()
        .map(|tool| &tool["function"])
        .collect();
    if !free {
        return Err(refused_choice(choice, &functions));
    }
    if functions.iter().any(|function| function["strict"] == true) {
        return Err(ApiError::invalid("strict tools are not supported"));
    }
    if !parallel {
        return Err(ApiError::invalid(
            "parallel_tool_calls false is not supported",
        ));
    }
    Ok(functions.into_iter().filter_map(tool).collect())
}

fn tool(function: &Value) -> Option<Tool> {
    Some(Tool {
        name: function["name"].as_str()?.to_owned(),
        parameters: match &function["parameters"] {
            Value::Null => json!({}),
            schema => schema.clone(),
        },
    })
}

/// Why a choice other than `none` and `auto` is not taken.
fn refused_choice(choice: Option<&Value>, functions: &[&Value]) -> ApiError {
    let message = match choice {
        Some(Value::String(choice)) if choice == "required" => {
            "tool_choice required is not supported"
        }
        Some(named @ Value::Object(_)) => {
            let name = &named["function"]["name"];
            let kind = &named["type"];
            let known =
                name.is_string() && functions.iter().any(|function| function["name"] == *name);
            if known && (kind.is_null() || kind == "function") {
                "a named tool_choice is not supported"
            } else {
                "invalid named tool_choice"
            }
        }
        _ => "invalid tool_choice",
    };
    ApiError::invalid(message)
}
