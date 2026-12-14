//! Union-free JSON Schema flattener & validator for MCP tool schemas (`rmcp 3.x` + `schemars`).
//!
//! Strictly guarantees **ZERO** `anyOf`, `oneOf`, or `allOf` keywords anywhere in any exported
//! tool schema (preventing Gemini/Antigravity HTTP 400, Anthropic rejections, and Codex CLI
//! schema corruption), collapses `Option<T>` nullable unions (`["string", "null"]` or
//! `anyOf: [T, null]`) into flat optional properties, inlines local `$defs`/`definitions` `$ref`s,
//! and sets `"additionalProperties": false` on object tool input schemas.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use kb_core::{KbError, KbResult};
use rmcp::model::JsonObject;
use schemars::{JsonSchema, generate::SchemaSettings};
use serde_json::{Map, Value};

/// Recursively audit a JSON Schema value for forbidden union combinators
/// (`anyOf`, `oneOf`, `allOf`). Returns the JSON paths of every violation found.
pub fn find_forbidden_schema_keywords(schema: &Value) -> Vec<String> {
    let mut violations = Vec::new();
    collect_forbidden_keywords(schema, "$", &mut violations);
    violations
}

fn collect_forbidden_keywords(val: &Value, path: &str, violations: &mut Vec<String>) {
    match val {
        Value::Object(map) => {
            for (k, v) in map {
                let child_path = format!("{path}.{k}");
                if matches!(k.as_str(), "anyOf" | "oneOf" | "allOf") {
                    violations.push(child_path.clone());
                }
                collect_forbidden_keywords(v, &child_path, violations);
            }
        }
        Value::Array(arr) => {
            for (i, item) in arr.iter().enumerate() {
                collect_forbidden_keywords(item, &format!("{path}[{i}]"), violations);
            }
        }
        _ => {}
    }
}

/// Fail-closed assertion that a JSON schema contains zero `anyOf`/`oneOf`/`allOf` keywords.
pub fn assert_union_free_schema(label: &str, schema: &Value) -> KbResult<()> {
    let violations = find_forbidden_schema_keywords(schema);
    if !violations.is_empty() {
        return Err(KbError::BadRequest(format!(
            "schema `{label}` contains forbidden union keywords: {}",
            violations.join(", ")
        )));
    }
    Ok(())
}

/// Generate a flat, self-contained, strictly union-free MCP `inputSchema` object for `T`
/// using `schemars` (JSON Schema draft 2020-12) wrapped with [`flatten_union_free_schema`].
pub fn flat_input_schema_for<T: JsonSchema>() -> KbResult<Arc<JsonObject>> {
    let generator = SchemaSettings::draft2020_12().into_generator();
    let root = generator.into_root_schema_for::<T>();
    let mut value = serde_json::to_value(root)
        .map_err(|e| KbError::Internal(format!("failed to serialize generated schema: {e}")))?;

    if let Some(obj) = value.as_object_mut() {
        obj.remove("$schema");
        obj.remove("title");
        obj.remove("description");
    }

    flatten_union_free_schema(&mut value)?;

    let obj = value
        .as_object_mut()
        .ok_or_else(|| KbError::BadRequest("MCP tool inputSchema must be a JSON object".into()))?;
    match obj.get("type").and_then(Value::as_str) {
        Some("object") => {}
        other => {
            return Err(KbError::BadRequest(format!(
                "MCP tool inputSchema root must have type \"object\", got {other:?}"
            )));
        }
    }
    obj.entry("properties".to_string())
        .or_insert_with(|| Value::Object(Map::new()));
    obj.insert("additionalProperties".to_string(), Value::Bool(false));

    assert_union_free_schema(std::any::type_name::<T>(), &value)?;

    let Value::Object(map) = value else {
        unreachable!("validated as JSON object above");
    };
    Ok(Arc::new(map))
}

/// Recursively flatten a JSON Schema value in place so it contains ZERO `anyOf`, `oneOf`, or
/// `allOf` combinators, zero `$defs`/`definitions` indirections, zero nullable type arrays, and
/// sets `"additionalProperties": false` on object schemas.
pub fn flatten_union_free_schema(schema: &mut Value) -> KbResult<()> {
    let defs = extract_root_defs(schema);
    let mut active_refs = Vec::new();
    resolve_refs_recursive(schema, &defs, &mut active_refs)?;

    if let Some(obj) = schema.as_object_mut() {
        obj.remove("$defs");
        obj.remove("definitions");
    }

    flatten_node(schema, true)?;
    assert_union_free_schema("flattened_schema", schema)?;
    Ok(())
}

fn extract_root_defs(schema: &Value) -> HashMap<String, Value> {
    let mut defs = HashMap::new();
    let Some(obj) = schema.as_object() else {
        return defs;
    };
    for container in ["$defs", "definitions"] {
        if let Some(map) = obj.get(container).and_then(Value::as_object) {
            for (name, def_val) in map {
                defs.insert(format!("#/{container}/{name}"), def_val.clone());
                defs.insert(name.clone(), def_val.clone());
            }
        }
    }
    defs
}

fn resolve_refs_recursive(
    node: &mut Value,
    defs: &HashMap<String, Value>,
    active_refs: &mut Vec<String>,
) -> KbResult<()> {
    match node {
        Value::Object(map) => {
            if let Some(ref_str) = map.get("$ref").and_then(Value::as_str).map(str::to_owned) {
                if active_refs.iter().any(|r| r == &ref_str) {
                    return Err(KbError::BadRequest(format!(
                        "cyclic schema $ref detected while flattening: `{ref_str}`"
                    )));
                }
                let lookup_key = ref_str
                    .strip_prefix("#/$defs/")
                    .or_else(|| ref_str.strip_prefix("#/definitions/"))
                    .unwrap_or(&ref_str);
                let target = defs
                    .get(&ref_str)
                    .or_else(|| defs.get(lookup_key))
                    .ok_or_else(|| {
                        KbError::BadRequest(format!(
                            "unresolved schema $ref `{ref_str}` during flattening"
                        ))
                    })?
                    .clone();

                let mut siblings = map.clone();
                siblings.remove("$ref");

                let mut resolved = target;
                active_refs.push(ref_str);
                resolve_refs_recursive(&mut resolved, defs, active_refs)?;
                active_refs.pop();

                // Merge referring sibling annotations (e.g., field description/default) onto resolved target.
                if let Value::Object(mut resolved_map) = resolved {
                    for (k, mut v) in siblings {
                        resolve_refs_recursive(&mut v, defs, active_refs)?;
                        resolved_map.insert(k, v);
                    }
                    *node = Value::Object(resolved_map);
                } else {
                    *node = resolved;
                }
                return Ok(());
            }

            let keys: Vec<String> = map.keys().cloned().collect();
            for key in keys {
                if matches!(key.as_str(), "$defs" | "definitions") {
                    continue;
                }
                if let Some(child) = map.get_mut(&key) {
                    resolve_refs_recursive(child, defs, active_refs)?;
                }
            }
        }
        Value::Array(arr) => {
            for item in arr {
                resolve_refs_recursive(item, defs, active_refs)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn flatten_node(node: &mut Value, is_root: bool) -> KbResult<()> {
    let Some(obj) = node.as_object_mut() else {
        return Ok(());
    };

    // 1. Recurse into nested subschemas first so inner unions/types are already flat.
    if let Some(Value::Object(props)) = obj.get_mut("properties") {
        for prop_schema in props.values_mut() {
            flatten_node(prop_schema, false)?;
        }
    }
    if let Some(items) = obj.get_mut("items") {
        flatten_node(items, false)?;
    }
    if let Some(Value::Array(prefix_items)) = obj.get_mut("prefixItems") {
        for item in prefix_items {
            flatten_node(item, false)?;
        }
    }
    if let Some(Value::Object(pattern_props)) = obj.get_mut("patternProperties") {
        for prop_schema in pattern_props.values_mut() {
            flatten_node(prop_schema, false)?;
        }
    }
    if let Some(add_props) = obj.get_mut("additionalProperties")
        && add_props.is_object()
    {
        flatten_node(add_props, false)?;
    }

    // 2. Flatten `allOf` combinators by merging object branches cleanly.
    if let Some(all_of_val) = obj.remove("allOf") {
        let branches = all_of_val
            .as_array()
            .ok_or_else(|| KbError::BadRequest("schema `allOf` keyword must be an array".into()))?;
        for branch in branches {
            let mut flat_branch = branch.clone();
            flatten_node(&mut flat_branch, false)?;
            merge_schema_into(obj, flat_branch)?;
        }
    }

    // 3. Flatten `anyOf` and `oneOf` combinators (nullable wrappers & flat scalar enums).
    for combinator in ["anyOf", "oneOf"] {
        if let Some(comb_val) = obj.remove(combinator) {
            let branches = comb_val.as_array().ok_or_else(|| {
                KbError::BadRequest(format!("schema `{combinator}` keyword must be an array"))
            })?;

            let mut flat_branches = Vec::with_capacity(branches.len());
            for branch in branches {
                let mut fb = branch.clone();
                flatten_node(&mut fb, false)?;
                if !is_null_schema(&fb) {
                    flat_branches.push(fb);
                }
            }

            if flat_branches.is_empty() {
                return Err(KbError::BadRequest(format!(
                    "schema `{combinator}` contained only null branches and cannot be flattened"
                )));
            } else if flat_branches.len() == 1 {
                merge_schema_into(obj, flat_branches.remove(0))?;
            } else if let Some(merged_enum) = try_merge_scalar_enum_branches(&flat_branches) {
                merge_schema_into(obj, merged_enum)?;
            } else {
                return Err(KbError::BadRequest(format!(
                    "schema `{combinator}` has {} incompatible non-null branches that cannot be flattened into a union-free schema",
                    flat_branches.len()
                )));
            }
        }
    }

    // 4. Collapse nullable JSON Schema 2020-12 `type: ["<T>", "null"]` arrays.
    if let Some(type_val) = obj.get("type").cloned()
        && let Some(types) = type_val.as_array()
    {
        let non_null: Vec<String> = types
            .iter()
            .filter_map(Value::as_str)
            .filter(|t| *t != "null")
            .map(str::to_owned)
            .collect();
        match non_null.as_slice() {
            [single] => {
                obj.insert("type".to_string(), Value::String(single.clone()));
            }
            [] => {
                return Err(KbError::BadRequest(
                    "schema `type` array contains only \"null\"".into(),
                ));
            }
            many => {
                return Err(KbError::BadRequest(format!(
                    "schema `type` array has multiple non-null types ({many:?}); union types are forbidden"
                )));
            }
        }
    }

    // 5. Remove OpenAPI-only `nullable` keyword and Rust-specific integer width formats
    //    (preserving numeric `minimum`/`maximum` bounds).
    obj.remove("nullable");
    if obj.get("type").and_then(Value::as_str) == Some("integer")
        && let Some(fmt) = obj.get("format").and_then(Value::as_str)
        && matches!(
            fmt,
            "uint"
                | "uint8"
                | "uint16"
                | "uint32"
                | "uint64"
                | "int8"
                | "int16"
                | "int32"
                | "int64"
        )
    {
        obj.remove("format");
    }

    // 6. Enforce `"additionalProperties": false` on object tool input schemas and object subschemas
    //    defining explicit properties.
    let is_object_schema =
        obj.get("type").and_then(Value::as_str) == Some("object") || obj.contains_key("properties");
    if is_object_schema {
        if is_root {
            obj.insert("type".to_string(), Value::String("object".to_string()));
            obj.insert("additionalProperties".to_string(), Value::Bool(false));
        } else if obj.contains_key("properties") && !obj.contains_key("additionalProperties") {
            obj.insert("additionalProperties".to_string(), Value::Bool(false));
        }
    }

    Ok(())
}

fn is_null_schema(val: &Value) -> bool {
    let Some(obj) = val.as_object() else {
        return false;
    };
    if obj.get("type").and_then(Value::as_str) == Some("null") {
        return true;
    }
    if obj.get("const").is_some_and(Value::is_null) {
        return true;
    }
    if let Some(arr) = obj.get("enum").and_then(Value::as_array)
        && !arr.is_empty()
        && arr.iter().all(Value::is_null)
    {
        return true;
    }
    false
}

/// Merge multiple flat scalar `const`/`enum` branches (e.g., `schemars` output for Rust unit enums
/// with per-variant docstrings: `oneOf: [{"const": "a", ...}, {"const": "b", ...}]`) into a single
/// flat `{"type": "string", "enum": ["a", "b"]}` schema.
fn try_merge_scalar_enum_branches(branches: &[Value]) -> Option<Value> {
    let mut inferred_type: Option<&'static str> = None;
    let mut values: Vec<Value> = Vec::new();

    for branch in branches {
        let obj = branch.as_object()?;
        // Reject branches with structural keywords (properties, items, etc.)
        if obj.contains_key("properties")
            || obj.contains_key("items")
            || obj.contains_key("required")
        {
            return None;
        }
        let branch_vals: Vec<Value> = if let Some(c) = obj.get("const") {
            vec![c.clone()]
        } else if let Some(arr) = obj.get("enum").and_then(Value::as_array) {
            arr.clone()
        } else {
            return None;
        };
        if branch_vals.is_empty() {
            return None;
        }
        for v in branch_vals {
            let t = scalar_json_type(&v)?;
            match inferred_type {
                None => inferred_type = Some(t),
                Some(prev) if prev == t => {}
                Some(_) => return None,
            }
            if !values.contains(&v) {
                values.push(v);
            }
        }
    }

    let scalar_type = inferred_type?;
    let mut out = Map::new();
    out.insert("type".to_string(), Value::String(scalar_type.to_string()));
    out.insert("enum".to_string(), Value::Array(values));
    Some(Value::Object(out))
}

fn scalar_json_type(v: &Value) -> Option<&'static str> {
    match v {
        Value::String(_) => Some("string"),
        Value::Bool(_) => Some("boolean"),
        Value::Number(n) if n.is_i64() || n.is_u64() => Some("integer"),
        Value::Number(_) => Some("number"),
        _ => None,
    }
}

fn merge_schema_into(target: &mut Map<String, Value>, source: Value) -> KbResult<()> {
    let Value::Object(src_map) = source else {
        return Err(KbError::BadRequest(
            "expected object schema branch while flattening combinator".into(),
        ));
    };

    for (k, v) in src_map {
        match k.as_str() {
            "properties" => {
                if let Value::Object(src_props) = v {
                    let entry = target
                        .entry("properties".to_string())
                        .or_insert_with(|| Value::Object(Map::new()));
                    if let Value::Object(dst_props) = entry {
                        for (pk, pv) in src_props {
                            dst_props.insert(pk, pv);
                        }
                    }
                }
            }
            "required" => {
                if let Value::Array(src_req) = v {
                    let entry = target
                        .entry("required".to_string())
                        .or_insert_with(|| Value::Array(Vec::new()));
                    if let Value::Array(dst_req) = entry {
                        let mut seen: HashSet<String> = dst_req
                            .iter()
                            .filter_map(Value::as_str)
                            .map(str::to_owned)
                            .collect();
                        for item in src_req {
                            if let Some(s) = item.as_str()
                                && seen.insert(s.to_owned())
                            {
                                dst_req.push(Value::String(s.to_owned()));
                            }
                        }
                    }
                }
            }
            "type" => {
                if let Some(existing) = target.get("type")
                    && existing != &v
                {
                    return Err(KbError::BadRequest(format!(
                        "conflicting schema `type` values during flatten: {existing} vs {v}"
                    )));
                }
                target.insert(k, v);
            }
            // Preserve parent description/default if already explicitly set on the field wrapper.
            "description" | "default" | "title" => {
                target.entry(k).or_insert(v);
            }
            _ => {
                target.entry(k).or_insert(v);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use schemars::JsonSchema;
    use serde::Deserialize;
    use serde_json::json;

    #[derive(Debug, Deserialize, JsonSchema)]
    #[serde(rename_all = "snake_case")]
    #[allow(dead_code)]
    enum SampleEnum {
        /// First variant doc.
        Alpha,
        /// Second variant doc.
        Beta,
    }

    #[derive(Debug, Deserialize, JsonSchema)]
    #[allow(dead_code)]
    struct SampleInput {
        /// Required query string.
        query: String,
        /// Optional nullable mode enum.
        mode: Option<SampleEnum>,
        /// Optional count.
        limit: Option<usize>,
        /// Optional tag list.
        tags: Option<Vec<String>>,
    }

    #[test]
    fn flattens_schemars_option_enum_and_sets_additional_properties_false() {
        let schema_obj = flat_input_schema_for::<SampleInput>().expect("flatten must succeed");
        let schema_val = Value::Object((*schema_obj).clone());

        assert!(
            find_forbidden_schema_keywords(&schema_val).is_empty(),
            "flattened schema must have 0 forbidden keywords: {schema_val}"
        );
        assert_eq!(schema_val["type"], "object");
        assert_eq!(schema_val["additionalProperties"], false);
        assert!(schema_val.get("$defs").is_none());
        assert!(schema_val.get("definitions").is_none());

        let props = schema_val["properties"].as_object().unwrap();
        assert_eq!(props["query"]["type"], "string");
        assert_eq!(props["mode"]["type"], "string");
        assert_eq!(props["mode"]["enum"], json!(["alpha", "beta"]));
        assert_eq!(props["limit"]["type"], "integer");
        assert_eq!(props["tags"]["type"], "array");
        assert_eq!(props["tags"]["items"]["type"], "string");
        assert_eq!(schema_val["required"], json!(["query"]));
    }

    #[test]
    fn flattens_raw_anyof_oneof_allof_and_rejects_incompatible_unions() {
        let mut raw = json!({
            "type": "object",
            "$defs": {
                "Mode": {
                    "oneOf": [
                        { "const": "fast", "description": "Fast mode" },
                        { "const": "deep", "description": "Deep mode" }
                    ]
                }
            },
            "properties": {
                "opt_str": {
                    "description": "Optional text",
                    "anyOf": [
                        { "type": "string" },
                        { "type": "null" }
                    ]
                },
                "opt_mode": {
                    "description": "Optional mode",
                    "anyOf": [
                        { "$ref": "#/$defs/Mode" },
                        { "type": "null" }
                    ]
                },
                "merged": {
                    "allOf": [
                        { "type": "object", "properties": { "a": { "type": "string" } }, "required": ["a"] },
                        { "type": "object", "properties": { "b": { "type": "integer" } } }
                    ]
                }
            },
            "required": ["merged"]
        });

        assert!(
            !find_forbidden_schema_keywords(&raw).is_empty(),
            "raw input must trigger detector before flattening"
        );
        flatten_union_free_schema(&mut raw).expect("flattening must succeed");
        assert!(
            find_forbidden_schema_keywords(&raw).is_empty(),
            "flattened schema must contain zero forbidden keywords: {raw}"
        );
        assert_eq!(raw["additionalProperties"], false);
        assert_eq!(raw["properties"]["opt_str"]["type"], "string");
        assert_eq!(raw["properties"]["opt_str"]["description"], "Optional text");
        assert_eq!(raw["properties"]["opt_mode"]["type"], "string");
        assert_eq!(
            raw["properties"]["opt_mode"]["enum"],
            json!(["fast", "deep"])
        );
        assert_eq!(
            raw["properties"]["merged"]["properties"]["a"]["type"],
            "string"
        );
        assert_eq!(
            raw["properties"]["merged"]["properties"]["b"]["type"],
            "integer"
        );
        assert_eq!(raw["properties"]["merged"]["additionalProperties"], false);

        // Incompatible union (string | integer) MUST fail closed!
        let mut bad = json!({
            "type": "object",
            "properties": {
                "ambiguous": {
                    "anyOf": [
                        { "type": "string" },
                        { "type": "integer" }
                    ]
                }
            }
        });
        assert!(flatten_union_free_schema(&mut bad).is_err());
    }
}
