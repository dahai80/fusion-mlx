# SPDX-License-Identifier: Apache-2.0
# Default-on grammar forcing for tool-bearing requests (#1730).
#
# For any chat request that carries tools and has no explicit grammar
# constraint, compile an llguidance grammar from the tool definitions so
# tool-call arguments follow the tokenizer's native tool format.
#
# Hermes uses structural tags around schema-valid JSON. Qwen Coder uses
# special-token wrappers and XML function/parameter elements; free-form
# string values terminate at the parameter delimiter while structured values
# retain their JSON schema constraints.
#
# Other markups (minimax XML, gemma4, mistral) are skipped with a log line
# rather than constrained with a wrong grammar.

import json
import logging
import os
import re

logger = logging.getLogger(__name__)

NL = chr(10)
HERMES_START = "<tool_call>"
HERMES_END = "</tool_call>"
STRUCT_END = "}" + NL + HERMES_END
QWEN_CODER_PARSER = "mlx_lm.tool_parsers.qwen3_coder"


def _lark_literal(value):
    return json.dumps(value, ensure_ascii=False)


def _rule_name(value):
    return re.sub(r"[^A-Za-z0-9_]+", "_", value).strip("_") or "unnamed"


def _is_string_schema(schema):
    if not isinstance(schema, dict):
        return False
    schema_type = schema.get("type")
    if isinstance(schema_type, str):
        return schema_type in ("string", "enum") or "enum" in schema
    if isinstance(schema_type, list):
        return bool(schema_type) and set(schema_type) <= {"string", "null"}
    return "enum" in schema and all(
        isinstance(item, str) or item is None for item in schema.get("enum", [])
    )


def _qwen_body_rule(body_rule, schema, value_rule):
    if _is_string_schema(schema):
        enum = schema.get("enum")
        if enum:
            alternatives = " | ".join(
                _lark_literal("null" if item is None else str(item)) for item in enum
            )
            return f"{body_rule}: ( {alternatives} )"
        return f"{body_rule}: {value_rule}"
    return f"{body_rule}: %json {json.dumps(schema, ensure_ascii=False)}"


def _build_qwen_coder_grammar(entries):
    rules = []
    tool_rules = []
    for index, (name, params) in enumerate(entries):
        fn_rule = f"function_{index}_{_rule_name(name)}"
        properties = params.get("properties")
        if not isinstance(properties, dict):
            properties = {}
        required = params.get("required")
        if not isinstance(required, list):
            required = []
        parameter_refs = []
        for parameter_name, schema in properties.items():
            parameter_name = str(parameter_name)
            rule_name = _rule_name(parameter_name)
            value_rule = f"{fn_rule}_value_{rule_name}"
            body_rule = f"{fn_rule}_body_{rule_name}"
            param_rule = f"{fn_rule}_parameter_{rule_name}"
            param_open = f"<parameter={parameter_name}>{chr(10)}"
            param_close = chr(10) + "</parameter>" + chr(10)
            if _is_string_schema(schema) and not schema.get("enum"):
                # Free-text values end lazily at the parameter delimiter;
                # the delimiter lives inside the terminal regex so values
                # containing '<' or newlines are never truncated.
                rules.append(f"{value_rule}[lazy]: /(.|\\n)*\\n<\\/parameter>\\n/")
                rules.append(f"{param_rule}: {_lark_literal(param_open)} {body_rule}")
            else:
                rules.append(
                    f"{param_rule}: {_lark_literal(param_open)}"
                    f" {body_rule} {_lark_literal(param_close)}"
                )
            rules.append(_qwen_body_rule(body_rule, schema, value_rule))
            if parameter_name in required:
                parameter_refs.append(param_rule)
            else:
                parameter_refs.append(f"{param_rule}?")
        parameter_seq = " ".join(parameter_refs)
        if not parameter_seq:
            parameter_seq = ""
        fn_open = chr(10) + f"<function={name}>" + chr(10)
        fn_close = "</function>" + chr(10)
        rules.append(
            f"{fn_rule}: {_lark_literal(fn_open)} {parameter_seq} "
            f"{_lark_literal(fn_close)}"
        )
        tool_rules.append(fn_rule)
    alternatives = " | ".join(tool_rules)
    rules.append(f"qwen_tool_call: {HERMES_START} ( {alternatives} ) {HERMES_END}")
    rules.append("start: free_text ( qwen_tool_call free_text )*")
    rules.append("free_text: /(.|\\n)*/")
    return "\n".join(rules) + "\n"


def tool_grammar_enabled():
    raw = os.environ.get("FUSION_MLX_TOOL_GRAMMAR")
    if raw is None:
        return True
    return raw.strip().lower() not in ("0", "false", "off", "no")


def _tool_entries(tools):
    entries = []
    for tool in tools:
        fn = getattr(tool, "function", None)
        if fn is None and isinstance(tool, dict):
            fn = tool.get("function")
        if isinstance(fn, dict):
            name = fn.get("name")
            params = fn.get("parameters")
        else:
            name = getattr(fn, "name", None)
            params = getattr(fn, "parameters", None)
        if not name:
            logger.debug("tool grammar: tool without name skipped")
            continue
        if not isinstance(params, dict):
            params = {"type": "object", "properties": {}}
        entries.append((str(name), params))
    return entries


def build_tool_grammar_spec(tools, tokenizer):
    if not getattr(tokenizer, "has_tool_calling", False):
        logger.debug("tool grammar: tokenizer has no tool-call markers")
        return None
    start = tokenizer.tool_call_start
    end = tokenizer.tool_call_end
    if start != HERMES_START or end != HERMES_END:
        logger.info(
            "tool grammar: unsupported tool-call markup (start=%r end=%r), skipping",
            [hex(ord(c)) for c in (start or "")],
            [hex(ord(c)) for c in (end or "")],
        )
        return None
    entries = _tool_entries(tools)
    if not entries:
        return None
    if getattr(tokenizer, "tool_parser", None) is not None:
        if tokenizer.tool_parser.__module__ == QWEN_CODER_PARSER:
            spec = _build_qwen_coder_grammar(entries)
            logger.info(
                "tool grammar: qwen coder XML grammar compiled for %d tool(s): %s",
                len(entries),
                ", ".join(name for name, _ in entries),
            )
            return spec
    import llguidance as lg

    tags = []
    for name, params in entries:
        begin = HERMES_START + NL + '{"name": "' + name + '", "arguments": '
        tags.append(
            lg.StructTag(
                trigger=HERMES_START, begin=begin, grammar=params, end=STRUCT_END
            )
        )
    try:
        spec = lg.StructTag.to_grammar(tags, assume_special=False)
    except Exception as exc:
        logger.warning("tool grammar: structural tag build failed: %s", exc)
        return None
    logger.info(
        "tool grammar: structural tag compiled for %d tool(s): %s",
        len(entries),
        ", ".join(name for name, _ in entries),
    )
    return spec


def compile_tool_grammar(engine, request):
    if not tool_grammar_enabled():
        return None
    tools = getattr(request, "tools", None)
    if not tools:
        return None
    if getattr(request, "code_mode", False):
        return None
    if getattr(request, "tool_choice", None) == "none":
        return None
    if getattr(request, "structured_outputs", None) is not None:
        return None
    if getattr(request, "response_format", None) is not None:
        return None
    tokenizer = getattr(engine, "_tokenizer", None)
    if tokenizer is None:
        logger.debug("tool grammar: engine has no tokenizer, skipping")
        return None
    spec = build_tool_grammar_spec(tools, tokenizer)
    if spec is None:
        return None
    from fusion_mlx.api.grammar import create_llguidance_matcher

    matcher = create_llguidance_matcher(tokenizer, {"grammar": spec, "format": "lark"})
    if matcher is None:
        logger.warning("tool grammar: llguidance compilation failed, skipping")
    else:
        logger.info("tool grammar: matcher compiled, constraining tool-call path")
    return matcher
