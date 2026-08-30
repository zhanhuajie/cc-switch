//! xAI (Grok) `Responses` request field sanitization for native Responses
//! upstreams.
//!
//! Codex 0.142+ sends `wire_api="responses"` requests carrying a handful of
//! OpenAI-backend-private fields and tool carriers that xAI's strict
//! `api.x.ai/v1/responses` serde parser rejects (HTTP 400/422). cc-switch's
//! Chat/Anthropic transforms already drop these on the way through, but the
//! *native* Responses passthrough forwards the body verbatim, so we scrub them
//! here.
//!
//! This is a faithful port of sub2api's `patchGrokResponsesBody`
//! (`backend/internal/service/openai_gateway_grok.go`), the production Go
//! gateway that routes Codex → Grok subscriptions. Every transform is a
//! deterministic field removal or structural lift — no semantic rewriting — so
//! the same input always yields the same output and the upstream prompt-cache
//! prefix stays stable across requests. Gated on the xAI OAuth path only (see
//! [`super::codex::provider_needs_responses_namespace_flatten`]), so no other
//! provider is ever touched.
//!
//! Run this *after* namespace flattening: by then Codex's `namespace` tools are
//! already lifted to top-level `function` tools, so the tool-type whitelist
//! below keeps them instead of dropping them.

use std::collections::HashSet;

use serde_json::{Map, Value};

/// Codex plugin-private fields removed recursively at any nesting depth.
const RECURSIVE_UNSUPPORTED_FIELDS: &[&str] = &["external_web_access"];

/// Top-level request fields xAI rejects regardless of model.
const TOP_LEVEL_UNSUPPORTED_FIELDS: &[&str] = &["prompt_cache_retention", "safety_identifier"];

/// Top-level sampling fields rejected specifically by grok-4.5.
const GROK_45_UNSUPPORTED_FIELDS: &[&str] = &[
    "presence_penalty",
    "presencePenalty",
    "frequency_penalty",
    "frequencyPenalty",
    "stop",
];

/// Tool `type` values xAI's Responses schema accepts. Sourced from xAI's own
/// serde error enumeration (which is more complete than sub2api's hand-copied
/// list — it includes `image_generation`). Any other `type` is a Codex/OpenAI
/// private carrier (`tool_search`, a stray `namespace`, `custom`, …) that the
/// strict parser would reject, so it is dropped.
const XAI_SUPPORTED_TOOL_TYPES: &[&str] = &[
    "function",
    "web_search",
    "x_search",
    "image_generation",
    "collections_search",
    "file_search",
    "code_execution",
    "code_interpreter",
    "mcp",
    "shell",
];

/// Strip xAI-unsupported fields and tools from a native Codex Responses request
/// body in place. Returns whether anything changed. Deterministic and
/// idempotent: running it twice on the same body changes nothing the second
/// time.
pub(crate) fn sanitize_xai_responses_request(body: &mut Value) -> bool {
    if !body.is_object() {
        return false;
    }

    let mut changed = false;

    // 1. Top-level fields xAI rejects for every model.
    for field in TOP_LEVEL_UNSUPPORTED_FIELDS {
        changed |= remove_top_level_field(body, field);
    }

    // 2. grok-4.5 additionally rejects these sampling knobs.
    if request_targets_grok_45(body) {
        for field in GROK_45_UNSUPPORTED_FIELDS {
            changed |= remove_top_level_field(body, field);
        }
    }

    // 3. Codex plugin-private flags buried at any depth (e.g. inside tools or
    //    tool parameter schemas).
    for field in RECURSIVE_UNSUPPORTED_FIELDS {
        changed |= remove_field_recursive(body, field);
    }

    // 4. Lift the `additional_tools` input carrier (Responses Lite private
    //    shape) up to top-level `tools` so the supported ones survive.
    changed |= promote_additional_tools(body);

    // 5. Drop `content: null` on reasoning input items — xAI's untagged enum
    //    deserializer refuses a present-but-null content field.
    changed |= strip_null_reasoning_content(body);

    // 6. Whitelist the tool types and clean a now-dangling `tool_choice`.
    changed |= filter_unsupported_tools(body);

    // 7. Collapse `anyOf`/`oneOf` unions sitting at a tool parameter root: xAI
    //    requires every tool parameter root to be a plain object.
    changed |= normalize_union_parameter_roots(body);

    changed
}

/// Whether the request's (possibly provider-prefixed) model resolves to
/// grok-4.5. Mirrors sub2api's suffix match: `foo/grok-4.5` counts.
fn request_targets_grok_45(body: &Value) -> bool {
    let Some(model) = body.get("model").and_then(Value::as_str) else {
        return false;
    };
    let mut model = model.trim();
    if let Some(idx) = model.rfind('/') {
        model = model[idx + 1..].trim();
    }
    model.eq_ignore_ascii_case("grok-4.5")
}

fn remove_top_level_field(body: &mut Value, field: &str) -> bool {
    body.as_object_mut()
        .and_then(|obj| obj.remove(field))
        .is_some()
}

/// Delete every occurrence of `field` in the tree, at any depth.
fn remove_field_recursive(value: &mut Value, field: &str) -> bool {
    match value {
        Value::Object(map) => {
            let mut changed = map.remove(field).is_some();
            for child in map.values_mut() {
                changed |= remove_field_recursive(child, field);
            }
            changed
        }
        Value::Array(items) => {
            let mut changed = false;
            for child in items.iter_mut() {
                changed |= remove_field_recursive(child, field);
            }
            changed
        }
        _ => false,
    }
}

fn is_additional_tools_item(item: &Value) -> bool {
    item.get("type").and_then(Value::as_str).map(str::trim) == Some("additional_tools")
}

/// Promote any `additional_tools` carrier items from `input` into top-level
/// `tools`, preserving top-level order and appending carrier tools in order,
/// de-duplicated. The carrier items themselves are removed from `input`.
fn promote_additional_tools(body: &mut Value) -> bool {
    // Clone `input` up front so the later mutable write-back to `body` doesn't
    // collide with the read borrow. Only pays the clone on the rare carrier path.
    let input_items: Vec<Value> = match body.get("input").and_then(Value::as_array) {
        Some(arr) if arr.iter().any(is_additional_tools_item) => arr.clone(),
        _ => return false,
    };

    // Seed merged tools + dedup keys from the existing top-level tools.
    let mut merged: Vec<Value> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    if let Some(tools) = body.get("tools").and_then(Value::as_array) {
        for tool in tools {
            seen.insert(tool_dedup_key(tool));
            merged.push(tool.clone());
        }
    }

    let mut filtered_input: Vec<Value> = Vec::with_capacity(input_items.len());
    let mut promoted = false;
    for item in input_items {
        if is_additional_tools_item(&item) {
            if let Some(carrier_tools) = item.get("tools").and_then(Value::as_array) {
                for tool in carrier_tools {
                    if seen.insert(tool_dedup_key(tool)) {
                        merged.push(tool.clone());
                        promoted = true;
                    }
                }
            }
            continue; // carrier item dropped regardless of dedup outcome
        }
        filtered_input.push(item);
    }

    if let Some(obj) = body.as_object_mut() {
        obj.insert("input".to_string(), Value::Array(filtered_input));
        if promoted {
            obj.insert("tools".to_string(), Value::Array(merged));
        }
    }
    // We reached here only because a carrier existed, so `input` changed.
    true
}

/// Stable dedup key for a tool: `(type, name)`, `(mcp, server_label)`, or the
/// serialized tool as a last resort. Mirrors sub2api's `grokResponsesToolDedupKey`.
fn tool_dedup_key(tool: &Value) -> String {
    let tool_type = tool
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if !tool_type.is_empty() {
        if let Some(name) = tool.get("name").and_then(Value::as_str) {
            let name = name.trim();
            if !name.is_empty() {
                return format!("type:{tool_type}\u{0}name:{name}");
            }
        }
        if tool_type == "mcp" {
            if let Some(label) = tool.get("server_label").and_then(Value::as_str) {
                let label = label.trim();
                if !label.is_empty() {
                    return format!("type:mcp\u{0}server_label:{label}");
                }
            }
        }
    }
    format!("json:{tool}")
}

fn strip_null_reasoning_content(body: &mut Value) -> bool {
    let Some(input) = body.get_mut("input").and_then(Value::as_array_mut) else {
        return false;
    };
    let mut changed = false;
    for item in input.iter_mut() {
        if item.get("type").and_then(Value::as_str).map(str::trim) != Some("reasoning") {
            continue;
        }
        if let Some(obj) = item.as_object_mut() {
            if matches!(obj.get("content"), Some(Value::Null)) {
                obj.remove("content");
                changed = true;
            }
        }
    }
    changed
}

/// Keep only whitelisted tool types and drop a `tool_choice` that now points at
/// a removed or unsupported tool.
fn filter_unsupported_tools(body: &mut Value) -> bool {
    let Some(tools) = body.get("tools").and_then(Value::as_array) else {
        return false;
    };
    let original_len = tools.len();
    let filtered: Vec<Value> = tools
        .iter()
        .filter(|tool| {
            let t = tool
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            XAI_SUPPORTED_TOOL_TYPES.contains(&t)
        })
        .cloned()
        .collect();

    let mut changed = false;
    if filtered.len() != original_len {
        if let Some(obj) = body.as_object_mut() {
            if filtered.is_empty() {
                obj.remove("tools");
            } else {
                obj.insert("tools".to_string(), Value::Array(filtered.clone()));
            }
        }
        changed = true;
    }

    if body.get("tool_choice").is_some() && should_drop_tool_choice(body, &filtered) {
        if let Some(obj) = body.as_object_mut() {
            obj.remove("tool_choice");
        }
        changed = true;
    }

    changed
}

/// Whether `tool_choice` should be dropped given the surviving `tools`. String
/// choices (`"auto"`, `"none"`, `"required"`) are always kept; object choices
/// are dropped when they reference an unsupported type or a function name that
/// no longer exists.
fn should_drop_tool_choice(body: &Value, tools: &[Value]) -> bool {
    let Some(tool_choice) = body.get("tool_choice") else {
        return false;
    };
    if tools.is_empty() {
        return true;
    }
    let Some(choice) = tool_choice.as_object() else {
        return false; // "auto"/"none"/"required" string choices stay
    };
    let choice_type = choice
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if choice_type.is_empty() {
        return false;
    }
    if !XAI_SUPPORTED_TOOL_TYPES.contains(&choice_type) {
        return true;
    }
    if choice_type == "function" {
        let choice_name = choice
            .get("name")
            .and_then(Value::as_str)
            .or_else(|| {
                choice
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
            })
            .unwrap_or("")
            .trim();
        if choice_name.is_empty() {
            return false;
        }
        let exists = tools.iter().any(|tool| {
            let t = tool
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let name = tool
                .get("name")
                .and_then(Value::as_str)
                .or_else(|| {
                    tool.get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                })
                .unwrap_or("")
                .trim();
            t == "function" && name == choice_name
        });
        return !exists;
    }
    false
}

/// Maximum `$ref`/union nesting followed while hunting for object branches.
/// Codex's `automation_update` nests one level (`oneOf` → `$ref` → `oneOf`);
/// the cap only exists so a malformed cyclic schema cannot spin forever.
const MAX_UNION_DEPTH: usize = 8;

/// Collapse `anyOf`/`oneOf` unions sitting at the *root* of a tool's parameter
/// schema. xAI requires every tool parameter root to be a plain object; Codex
/// Desktop's `mcp__codex_app__automation_update` puts a discriminated union
/// there (`mode` = view/create/update/delete), which the strict parser rejects
/// with `invalid_client_tool_schema: tool parameter root must be an object
/// type`. Unions nested inside a *property* are legal and are left alone.
///
/// Every object branch is merged into one object rather than picking a single
/// branch, so the model keeps access to all variants. Properties that disagree
/// between branches (the `mode` discriminator, typically) become a
/// property-level `anyOf`; `required` narrows to the intersection so no
/// variant's mandatory field is forced onto the others. Fail-open: a union with
/// no object branch is left exactly as-is for the upstream to judge.
fn normalize_union_parameter_roots(body: &mut Value) -> bool {
    let Some(tools) = body.get_mut("tools").and_then(Value::as_array_mut) else {
        return false;
    };
    let mut changed = false;
    for tool in tools.iter_mut() {
        for key in ["parameters", "input_schema"] {
            if let Some(schema) = tool.get_mut(key) {
                changed |= collapse_union_root(schema);
            }
        }
    }
    changed
}

/// Collapse one schema's root union in place. Returns whether it changed.
fn collapse_union_root(schema: &mut Value) -> bool {
    if !schema.is_object() {
        return false;
    }
    if schema.get("oneOf").is_none() && schema.get("anyOf").is_none() {
        return false;
    }

    // Keep an immutable copy around: branches `$ref` back into the root `$defs`.
    let root = schema.clone();
    let mut branches = Vec::new();
    for key in ["oneOf", "anyOf"] {
        if let Some(list) = root.get(key).and_then(Value::as_array) {
            for branch in list {
                collect_object_branches(&root, branch, 0, &mut branches);
            }
        }
    }
    if branches.is_empty() {
        return false;
    }

    let mut properties = Map::new();
    let mut required: Option<Vec<String>> = None;
    let mut every_branch_closed = true;

    for branch in &branches {
        if let Some(branch_props) = branch.get("properties").and_then(Value::as_object) {
            for (name, value) in branch_props {
                match properties.get(name) {
                    None => {
                        properties.insert(name.clone(), value.clone());
                    }
                    Some(existing) if existing == value => {}
                    Some(existing) => {
                        let merged = merge_alternatives(existing, value);
                        properties.insert(name.clone(), merged);
                    }
                }
            }
        }

        let branch_required: Vec<String> = branch
            .get("required")
            .and_then(Value::as_array)
            .map(|list| {
                list.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        required = Some(match required {
            None => branch_required,
            Some(shared) => shared
                .into_iter()
                .filter(|name| branch_required.contains(name))
                .collect(),
        });

        if branch.get("additionalProperties") != Some(&Value::Bool(false)) {
            every_branch_closed = false;
        }
    }

    // Anything already declared at the root was valid there, so it wins over a
    // branch of the same name.
    if let Some(root_props) = root.get("properties").and_then(Value::as_object) {
        for (name, value) in root_props {
            properties.insert(name.clone(), value.clone());
        }
    }

    let Some(obj) = schema.as_object_mut() else {
        return false;
    };
    obj.remove("oneOf");
    obj.remove("anyOf");
    obj.insert("type".to_string(), Value::String("object".to_string()));
    obj.insert("properties".to_string(), Value::Object(properties));
    match required {
        Some(list) if !list.is_empty() => {
            obj.insert(
                "required".to_string(),
                Value::Array(list.into_iter().map(Value::String).collect()),
            );
        }
        _ => {
            obj.remove("required");
        }
    }
    // A single branch is lifted verbatim, so its closedness still holds. Once
    // several branches are merged it cannot: an unresolvable `$ref` branch is
    // skipped silently, and a closed root would then reject that variant's
    // fields outright.
    if every_branch_closed && branches.len() == 1 {
        obj.insert("additionalProperties".to_string(), Value::Bool(false));
    } else {
        obj.remove("additionalProperties");
    }

    true
}

/// Walk a union branch, following local `$ref`s and nested unions, collecting
/// every object-shaped schema it can reach.
fn collect_object_branches(root: &Value, node: &Value, depth: usize, out: &mut Vec<Value>) {
    if depth > MAX_UNION_DEPTH || !node.is_object() {
        return;
    }

    if let Some(reference) = node.get("$ref").and_then(Value::as_str) {
        if let Some(target) = resolve_local_ref(root, reference) {
            collect_object_branches(root, target, depth + 1, out);
        }
        return;
    }

    let mut nested_union = false;
    for key in ["oneOf", "anyOf"] {
        if let Some(list) = node.get(key).and_then(Value::as_array) {
            nested_union = true;
            for branch in list {
                collect_object_branches(root, branch, depth + 1, out);
            }
        }
    }
    if nested_union {
        return;
    }

    let is_object = node.get("type").and_then(Value::as_str) == Some("object")
        || node.get("properties").is_some();
    if is_object && !out.contains(node) {
        out.push(node.clone());
    }
}

/// Resolve a local `#/...` JSON pointer against the schema root. Remote refs
/// are not resolvable here and yield `None`, which makes the caller fail open.
fn resolve_local_ref<'a>(root: &'a Value, reference: &str) -> Option<&'a Value> {
    let pointer = reference.strip_prefix('#')?;
    if pointer.is_empty() {
        return Some(root);
    }
    root.pointer(pointer)
}

/// Combine two conflicting property schemas into a property-level `anyOf`,
/// flattening an existing wrapper so repeated merges stay flat.
fn merge_alternatives(existing: &Value, incoming: &Value) -> Value {
    let existing_obj = existing.as_object();
    let is_bare_wrapper = existing_obj
        .map(|obj| obj.contains_key("anyOf") && !obj.contains_key("type"))
        .unwrap_or(false);

    let mut alternatives: Vec<Value> = if is_bare_wrapper {
        existing
            .get("anyOf")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default()
    } else {
        vec![existing.clone()]
    };
    if !alternatives.contains(incoming) {
        alternatives.push(incoming.clone());
    }

    let mut merged = Map::new();
    // Keep the first description we saw so the model still gets the hint.
    let description = existing
        .get("description")
        .or_else(|| incoming.get("description"))
        .cloned();
    if let Some(description) = description {
        merged.insert("description".to_string(), description);
    }
    merged.insert("anyOf".to_string(), Value::Array(alternatives));
    Value::Object(merged)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn strips_external_web_access_recursively() {
        let mut body = json!({
            "model": "grok-4.5",
            "external_web_access": true,
            "tools": [
                {"type": "function", "name": "f", "external_web_access": true,
                 "parameters": {"type": "object", "q": {"external_web_access": true}}}
            ],
            "metadata": {"external_web_access": false}
        });
        assert!(sanitize_xai_responses_request(&mut body));
        let s = body.to_string();
        assert!(!s.contains("external_web_access"), "left over: {s}");
    }

    #[test]
    fn strips_top_level_unsupported_fields() {
        let mut body = json!({
            "model": "grok-4.5",
            "prompt_cache_retention": "24h",
            "safety_identifier": "abc"
        });
        assert!(sanitize_xai_responses_request(&mut body));
        assert!(body.get("prompt_cache_retention").is_none());
        assert!(body.get("safety_identifier").is_none());
    }

    #[test]
    fn strips_grok_45_only_sampling_fields() {
        let mut body = json!({
            "model": "grok-4.5",
            "presence_penalty": 0.1,
            "frequency_penalty": 0.2,
            "stop": ["x"]
        });
        assert!(sanitize_xai_responses_request(&mut body));
        assert!(body.get("presence_penalty").is_none());
        assert!(body.get("frequency_penalty").is_none());
        assert!(body.get("stop").is_none());
    }

    #[test]
    fn keeps_sampling_fields_for_non_grok_45() {
        let mut body = json!({
            "model": "grok-4-fast",
            "presence_penalty": 0.1,
            "stop": ["x"]
        });
        // No unsupported fields present, so no change and knobs preserved.
        assert!(!sanitize_xai_responses_request(&mut body));
        assert_eq!(body.get("presence_penalty"), Some(&json!(0.1)));
        assert_eq!(body.get("stop"), Some(&json!(["x"])));
    }

    #[test]
    fn matches_grok_45_with_provider_prefix() {
        let mut body = json!({"model": "xai/grok-4.5", "stop": ["x"]});
        assert!(sanitize_xai_responses_request(&mut body));
        assert!(body.get("stop").is_none());
    }

    #[test]
    fn promotes_additional_tools_dedup() {
        let mut body = json!({
            "model": "grok-4.5",
            "tools": [{"type": "function", "name": "kept"}],
            "input": [
                {"type": "message", "role": "user", "content": "hi"},
                {"type": "additional_tools", "tools": [
                    {"type": "function", "name": "kept"},
                    {"type": "function", "name": "extra"}
                ]}
            ]
        });
        assert!(sanitize_xai_responses_request(&mut body));
        // carrier removed from input
        let input = body.get("input").unwrap().as_array().unwrap();
        assert_eq!(input.len(), 1);
        assert!(input.iter().all(|i| !is_additional_tools_item(i)));
        // extra promoted, kept not duplicated
        let tools = body.get("tools").unwrap().as_array().unwrap();
        let names: Vec<&str> = tools
            .iter()
            .map(|t| t.get("name").and_then(Value::as_str).unwrap())
            .collect();
        assert_eq!(names, vec!["kept", "extra"]);
    }

    #[test]
    fn strips_null_reasoning_content() {
        let mut body = json!({
            "model": "grok-4.5",
            "input": [
                {"type": "reasoning", "content": null, "id": "r1"},
                {"type": "reasoning", "content": [{"text": "keep"}], "id": "r2"}
            ]
        });
        assert!(sanitize_xai_responses_request(&mut body));
        let input = body.get("input").unwrap().as_array().unwrap();
        assert!(input[0].get("content").is_none());
        assert!(input[1].get("content").is_some());
    }

    #[test]
    fn filters_unsupported_tool_types() {
        let mut body = json!({
            "model": "grok-4.5",
            "tools": [
                {"type": "function", "name": "f"},
                {"type": "tool_search"},
                {"type": "custom", "name": "c"},
                {"type": "mcp", "server_label": "s"}
            ]
        });
        assert!(sanitize_xai_responses_request(&mut body));
        let types: Vec<&str> = body
            .get("tools")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t.get("type").and_then(Value::as_str).unwrap())
            .collect();
        assert_eq!(types, vec!["function", "mcp"]);
    }

    #[test]
    fn drops_dangling_function_tool_choice() {
        let mut body = json!({
            "model": "grok-4.5",
            "tools": [{"type": "tool_search"}],
            "tool_choice": {"type": "function", "name": "gone"}
        });
        assert!(sanitize_xai_responses_request(&mut body));
        // tool_search filtered → no tools → tool_choice dropped
        assert!(body.get("tools").is_none());
        assert!(body.get("tool_choice").is_none());
    }

    #[test]
    fn keeps_valid_function_tool_choice() {
        let mut body = json!({
            "model": "grok-4.5",
            "tools": [{"type": "function", "name": "run"}],
            "tool_choice": {"type": "function", "name": "run"}
        });
        assert!(!sanitize_xai_responses_request(&mut body));
        assert_eq!(
            body.get("tool_choice").unwrap(),
            &json!({"type": "function", "name": "run"})
        );
    }

    #[test]
    fn keeps_string_tool_choice() {
        let mut body = json!({
            "model": "grok-4.5",
            "tools": [{"type": "function", "name": "run"}],
            "tool_choice": "auto"
        });
        assert!(!sanitize_xai_responses_request(&mut body));
        assert_eq!(body.get("tool_choice").unwrap(), &json!("auto"));
    }

    #[test]
    fn noop_on_clean_request() {
        let mut body = json!({
            "model": "grok-4.5",
            "input": [{"type": "message", "role": "user", "content": "hi"}],
            "tools": [{"type": "function", "name": "f"}]
        });
        assert!(!sanitize_xai_responses_request(&mut body));
    }

    #[test]
    fn idempotent_second_pass() {
        let mut body = json!({
            "model": "grok-4.5",
            "external_web_access": true,
            "prompt_cache_retention": "24h",
            "tools": [{"type": "function", "name": "f"}, {"type": "tool_search"}]
        });
        assert!(sanitize_xai_responses_request(&mut body));
        // second pass finds nothing left to change
        assert!(!sanitize_xai_responses_request(&mut body));
    }

    /// The shape Codex Desktop actually ships for `automation_update`: a root
    /// that claims `type: object` but carries a `oneOf` of `$ref`s, one of
    /// which is itself a bare `oneOf`. This is what xAI 400s on.
    fn automation_update_parameters() -> Value {
        json!({
            "type": "object",
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "oneOf": [
                {"$ref": "#/$defs/__schema0"},
                {"$ref": "#/$defs/__schema3"}
            ],
            "$defs": {
                "__schema0": {
                    "type": "object",
                    "properties": {
                        "mode": {"type": "string", "const": "view"},
                        "id": {"$ref": "#/$defs/__schema2"}
                    },
                    "required": ["mode", "id"],
                    "additionalProperties": false
                },
                "__schema2": {"type": "string", "minLength": 1},
                "__schema3": {
                    "oneOf": [{"$ref": "#/$defs/__schema4"}]
                },
                "__schema4": {
                    "type": "object",
                    "properties": {
                        "mode": {"type": "string", "const": "create"},
                        "name": {"type": "string"}
                    },
                    "required": ["mode", "name"],
                    "additionalProperties": false
                }
            }
        })
    }

    #[test]
    fn collapses_automation_update_union_root() {
        let mut body = json!({
            "model": "grok-4.6",
            "tools": [{
                "type": "function",
                "name": "mcp__codex_app__automation_update",
                "parameters": automation_update_parameters()
            }]
        });
        assert!(sanitize_xai_responses_request(&mut body));

        let params = &body["tools"][0]["parameters"];
        assert_eq!(params["type"], "object");
        assert!(params.get("oneOf").is_none(), "root union survived: {params}");
        assert!(params.get("anyOf").is_none());

        // Both variants' properties survive, reachable through the nested union.
        let props = params["properties"].as_object().expect("properties");
        assert!(props.contains_key("id"), "lost view-branch field: {params}");
        assert!(props.contains_key("name"), "lost create-branch field: {params}");

        // The discriminator disagrees between branches, so it becomes an anyOf.
        let mode = &props["mode"];
        let alternatives = mode["anyOf"].as_array().expect("mode anyOf");
        assert_eq!(alternatives.len(), 2, "mode not merged: {mode}");

        // `mode` is required by every branch; `id`/`name` only by one each.
        let required: Vec<&str> = params["required"]
            .as_array()
            .expect("required")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert_eq!(required, vec!["mode"]);

        // Two branches were merged, so the root must not stay closed.
        assert!(params.get("additionalProperties").is_none());

        // `$defs` stays: the lifted properties still `$ref` into it.
        assert!(params.get("$defs").is_some());
    }

    #[test]
    fn union_root_collapse_is_idempotent() {
        let mut body = json!({
            "model": "grok-4.6",
            "tools": [{
                "type": "function",
                "name": "mcp__codex_app__automation_update",
                "parameters": automation_update_parameters()
            }]
        });
        assert!(sanitize_xai_responses_request(&mut body));
        let first = body.clone();
        assert!(!sanitize_xai_responses_request(&mut body));
        assert_eq!(first, body);
    }

    #[test]
    fn single_branch_lift_keeps_closed_root() {
        let mut body = json!({
            "model": "grok-4.6",
            "tools": [{
                "type": "function",
                "name": "f",
                "parameters": {
                    "oneOf": [{
                        "type": "object",
                        "properties": {"q": {"type": "string"}},
                        "required": ["q"],
                        "additionalProperties": false
                    }]
                }
            }]
        });
        assert!(sanitize_xai_responses_request(&mut body));
        let params = &body["tools"][0]["parameters"];
        assert_eq!(params["type"], "object");
        assert_eq!(params["additionalProperties"], false);
        assert_eq!(params["required"][0], "q");
    }

    #[test]
    fn leaves_union_without_object_branch_untouched() {
        let mut body = json!({
            "model": "grok-4.6",
            "tools": [{
                "type": "function",
                "name": "f",
                "parameters": {"oneOf": [{"type": "string"}, {"type": "number"}]}
            }]
        });
        let before = body.clone();
        assert!(!sanitize_xai_responses_request(&mut body));
        assert_eq!(before, body, "fail-open expected");
    }

    #[test]
    fn leaves_property_level_unions_untouched() {
        let mut body = json!({
            "model": "grok-4.6",
            "tools": [{
                "type": "function",
                "name": "f",
                "parameters": {
                    "type": "object",
                    "properties": {"q": {"anyOf": [{"type": "string"}, {"type": "null"}]}},
                    "required": ["q"]
                }
            }]
        });
        let before = body.clone();
        assert!(!sanitize_xai_responses_request(&mut body));
        assert_eq!(before, body);
    }

    #[test]
    fn root_properties_win_over_branch_properties() {
        let mut body = json!({
            "model": "grok-4.6",
            "tools": [{
                "type": "function",
                "name": "f",
                "parameters": {
                    "type": "object",
                    "properties": {"shared": {"type": "string", "description": "root"}},
                    "anyOf": [
                        {"type": "object", "properties": {"shared": {"type": "number"}}}
                    ]
                }
            }]
        });
        assert!(sanitize_xai_responses_request(&mut body));
        let shared = &body["tools"][0]["parameters"]["properties"]["shared"];
        assert_eq!(shared["type"], "string");
        assert_eq!(shared["description"], "root");
    }
}
