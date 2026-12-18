#include "models/nemochonk/prompt.h"
#include "models/nemochonk/arch.h"

namespace seppia::models::nemochonk {
namespace {

inline constexpr std::string_view k_nemochonk_default_template =
    R"jinja({%- macro rstrip_spaces(s) -%}
    {%- set ns_r = namespace(end=s | length) -%}
    {%- for _ in range(s | length) -%}
        {%- if ns_r.end > 0 and s[ns_r.end - 1] == ' ' -%}
            {%- set ns_r.end = ns_r.end - 1 -%}
        {%- endif -%}
    {%- endfor -%}
    {{- s[:ns_r.end] -}}
{%- endmacro -%}
{%- macro content(message, state, trim_tail=false, keep_think=true) -%}
    {%- set state.sep = '\n\n' if state.text else '' -%}
    {%- if message.content is string and message.content -%}
        {{- state.sep + (rstrip_spaces(message.content) if trim_tail else message.content) -}}
        {%- set state.text = true -%}
    {%- elif message.content -%}
        {%- set ns_c = namespace(last_text=-1) -%}
        {%- for part in message.content -%}
            {%- if part.type == 'text' and part.text -%}
                {%- set ns_c.last_text = loop.index0 -%}
            {%- endif -%}
        {%- endfor -%}
        {%- for part in message.content -%}
            {%- if part.type == 'text' -%}
                {%- if part.text -%}
                    {%- set t = rstrip_spaces(part.text) if (trim_tail and loop.index0 == ns_c.last_text) else part.text -%}
                    {{- state.sep + t -}}
                    {%- set state.sep = '' -%}
                    {%- set state.text = true -%}
                {%- endif -%}
            {%- elif part.type in ['image', 'image_url'] and message.role in ['user', 'tool'] -%}
                {{- '[IMG]' -}}
                {%- set state.sep = '' -%}
                {%- set state.text = false -%}
            {%- elif part.type == 'thinking' and message.role == 'assistant' -%}
                {%- if keep_think -%}
                    {{- '[THINK]' + part.thinking -}}
                    {%- set state.sep = '' -%}
                    {%- set state.text = false -%}
                    {%- if part.closed is not defined or part.closed -%}
                        {{- '[/THINK]' -}}
                    {%- endif -%}
                {%- endif -%}
            {%- else -%}
                {{- raise_exception('Unsupported content for ' + message.role) -}}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
{%- endmacro -%}

{{- bos_token -}}
{%- set ns = namespace(first_user=true, calls=[], results=[], text=false, last_user_idx=-1) -%}
{%- for message in messages -%}
    {%- if message.role == 'user' -%}
        {%- set ns.last_user_idx = loop.index0 -%}
    {%- endif -%}
{%- endfor -%}
{%- set keep_all_thinking = preserve_thinking | default(false) -%}
{%- for message in messages -%}
    {%- set first = loop.first or messages[loop.index0 - 1].role != message.role -%}
    {%- set last = loop.last or messages[loop.index].role != message.role -%}
    {%- if first or message.role == 'system' -%}
        {%- set ns.text = false -%}
    {%- endif -%}
    {%- if message.role == 'system' -%}
        {{- '[SYSTEM_PROMPT]' + content(message, ns) + '[/SYSTEM_PROMPT]' -}}
    {%- elif message.role == 'user' -%}
        {%- if ns.first_user -%}
            {%- set ns.first_user = false -%}
            {%- if tools -%}
                {{- '[AVAILABLE_TOOLS][' -}}
                {%- for tool in tools -%}
                    {%- set fn = tool.function -%}
                    {%- set spec = {'name': fn.name, 'description': fn.description or '', 'parameters': fn.parameters or {}} -%}
                    {{- {'type': 'function', 'function': spec} | tojson -}}
                    {%- if not loop.last %}{{ ', ' }}{% endif -%}
                {%- endfor -%}
                {{- '][/AVAILABLE_TOOLS]' -}}
            {%- endif -%}
            {%- set effort = reasoning_effort | default('high', true) -%}
            {%- if effort not in ['low', 'high', 'max'] -%}
                {{- raise_exception('reasoning_effort must be low, high or max') -}}
            {%- endif -%}
            {%- set settings = {'reasoning_effort': effort} -%}
            {%- if json_schema is defined and json_schema is not none -%}
                {%- set settings = {'json_schema': json_schema, 'reasoning_effort': effort} -%}
            {%- endif -%}
            {{- '[MODEL_SETTINGS]' + (settings | tojson) + '[/MODEL_SETTINGS]' -}}
        {%- endif -%}
        {%- if first %}{{ '[INST]' }}{% endif -%}
        {{- content(message, ns) -}}
        {%- if last %}{{ '[/INST]' }}{% endif -%}
    {%- elif message.role == 'assistant' -%}
        {%- set keep_think = keep_all_thinking or (loop.index0 >= ns.last_user_idx) -%}
        {%- if keep_think and message.reasoning_content -%}
            {{- '[THINK]' + message.reasoning_content + '[/THINK]' -}}
            {%- set ns.text = false -%}
        {%- endif -%}
        {%- set trim_tail = last and (not message.prefix) -%}
        {{- content(message, ns, trim_tail, keep_think) -}}
        {%- if first %}{% set ns.calls = [] %}{% endif -%}
        {%- set ns.calls = ns.calls + (message.tool_calls or []) -%}
        {%- if last -%}
            {%- for call in ns.calls -%}
                {%- set args = call.function.arguments or {} -%}
                {{- '[TOOL_CALLS]' + call.function.name + '[ARGS]' -}}
                {{- args if args is string else args | tojson -}}
            {%- endfor -%}
            {%- if not message.prefix %}{{ eos_token }}{% endif -%}
        {%- endif -%}
    {%- elif message.role == 'tool' -%}
        {%- set ns.results = ns.results + [message] -%}
        {%- if last -%}
            {%- set ids = ns.calls | map(attribute='id') | list -%}
            {%- for id in ids if id -%}
                {%- for result in ns.results if result.tool_call_id == id -%}
                    {{- '[TOOL_RESULTS]' + content(result, namespace(text=false)) + '[/TOOL_RESULTS]' -}}
                {%- endfor -%}
            {%- endfor -%}
            {%- for result in ns.results if not result.tool_call_id or result.tool_call_id not in ids -%}
                {{- '[TOOL_RESULTS]' + content(result, namespace(text=false)) + '[/TOOL_RESULTS]' -}}
            {%- endfor -%}
            {%- set ns.results = [] -%}
            {%- set ns.calls = [] -%}
        {%- endif -%}
    {%- else -%}
        {{- raise_exception('Unsupported role: ' + message.role) -}}
    {%- endif -%}
{%- endfor -%})jinja";

}  // namespace

const text::ChatDialect& chat_dialect() noexcept {
    static constexpr text::ChatDialect k_dialect{
        .name = "tekken_v15",
        .framing = text::ChatFraming::inline_tags,
        .effort_policy = text::EffortPolicy::three_tier_lhm,
        .strip_generation_tags = false,
        .require_template = false,
        .add_generation_prompt = true,
        .normalize_content_parts = true,
        .trim_stream_text = false,
        .strip_leading_newline_after_think = true,
        .probe_token = "[INST]",
        .probe_token_alt = "[MODEL_SETTINGS]",
        .turn_open = {},
        .turn_close = {},
        .text_channel = {},
        .thinking_channel = {},
        .tool_json_channel = {},
        .tool_text_channel = {},
        .tool_error_channel = {},
        .think_open = "[THINK]",
        .think_close = "[/THINK]",
        .tool_open = "[TOOL_CALLS]",
        .tool_close = {},
        .required_stops = {"</s>"},
        .optional_stops = {},
        .grammar_hard_stops = {"</s>"},
        .image_placeholder = "[IMG]",
        .fallback_image_placeholder_id = k_img_token_id,
        .fallback_template = k_nemochonk_default_template,
        .required_template_tokens = {"[AVAILABLE_TOOLS]", "[TOOL_RESULTS]"},
        .tag_tools = {},
        .tool_framing = text::ToolFraming::control_token_json,
        .tool_args_sep = "[ARGS]",
        .tool_call_id_sep = "[CALL_ID]",
    };
    return k_dialect;
}

}  // namespace seppia::models::nemochonk
