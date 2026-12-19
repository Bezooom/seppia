#include "models/deepseek/prompt.h"

namespace seppia::models::deepseek {
namespace {

inline constexpr std::string_view k_deepseek_default_template = R"jinja({%- macro render_content(content) -%}
    {%- if content is string -%}
        {{- content -}}
    {%- elif content is iterable and content is not mapping -%}
        {%- for item in content -%}
            {%- if item is string -%}
                {{- item -}}
            {%- elif item.get('type') == 'text' -%}
                {{- item.get('text', '') | default('', true) -}}
            {%- elif item.get('type') in ('image', 'image_url') -%}
                {{- '<｜image｜>' -}}
            {%- endif -%}
        {%- endfor -%}
    {%- elif content is not none -%}
        {{- content | tojson -}}
    {%- endif -%}
{%- endmacro -%}
{%- macro render_tool_calls(tool_calls) -%}
{{- '\n<｜DSML｜function_calls>\n' -}}
{%- for tc in tool_calls -%}
    {%- set fn = tc.function if tc.function is mapping else tc -%}
    {%- set name = fn.get('name', '') -%}
    {%- set args = fn.get('arguments') -%}
    {{- '<｜DSML｜invoke name="' ~ name ~ '">\n' -}}
    {%- if args is mapping -%}
        {%- for k, v in args | items -%}
            {%- if v is string -%}
                {{- '<｜DSML｜parameter name="' ~ k ~ '" string="true">' ~ v ~ '</｜DSML｜parameter>\n' -}}
            {%- else -%}
                {{- '<｜DSML｜parameter name="' ~ k ~ '" string="false">' ~ (v | tojson) ~ '</｜DSML｜parameter>\n' -}}
            {%- endif -%}
        {%- endfor -%}
    {%- elif args is string and (args | trim) != '' -%}
        {{- args ~ '\n' -}}
    {%- endif -%}
    {{- '</｜DSML｜invoke>\n' -}}
{%- endfor -%}
{{- '</｜DSML｜function_calls>' -}}
{%- endmacro -%}
{%- set enable_thinking = enable_thinking | default(true) -%}
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- set drop_thinking = drop_thinking | default(not (tools | default(false))) -%}
{%- if not enable_thinking or reasoning_effort == 'none' -%}
    {%- set budget = 0 -%}
{%- elif reasoning_effort in ('low', 'minimal') -%}
    {%- set budget = 50 -%}
{%- elif reasoning_effort == 'max' -%}
    {%- set budget = 100 -%}
{%- else -%}
    {%- set budget = 75 -%}
{%- endif -%}
{{- '<｜begin▁of▁sentence｜>' -}}
{%- set ns = namespace(sys='', last_user=-1) -%}
{%- for m in messages -%}
    {%- if m.get('role') in ('system', 'developer') -%}
        {%- set ns.sys = ns.sys ~ ('\n' if ns.sys else '') ~ render_content(m.get('content')) -%}
    {%- elif m.get('role') == 'user' -%}
        {%- set ns.last_user = loop.index0 -%}
    {%- endif -%}
{%- endfor -%}
{%- if ns.sys -%}
    {{- ns.sys ~ '\n' -}}
{%- endif -%}
{%- if budget > 0 -%}
    {{- 'Reasoning Effort: ' ~ (budget | string) ~ '\n' -}}
{%- endif -%}
{%- if tools -%}
    {{- '## Tools\n' -}}
    {%- for tool in tools -%}
        {{- (tool | tojson) ~ '\n' -}}
    {%- endfor -%}
{%- endif -%}
{%- for m in messages -%}
    {%- set role = m.get('role') -%}
    {%- if role == 'user' -%}
        {{- '<｜User｜>' ~ render_content(m.get('content')) -}}
    {%- elif role == 'assistant' -%}
        {%- set rc = '' -%}
        {%- if not drop_thinking or loop.index0 >= ns.last_user -%}
            {%- if 'reasoning_content' in m and m['reasoning_content'] is not none -%}
                {%- set rc = m['reasoning_content'] | string -%}
            {%- elif 'reasoning' in m and m['reasoning'] is not none -%}
                {%- set rc = m['reasoning'] | string -%}
            {%- endif -%}
        {%- endif -%}
        {{- '<｜Assistant｜>' -}}
        {%- if rc -%}
            {{- '<think>' ~ rc ~ '</think>' -}}
        {%- endif -%}
        {{- render_content(m.get('content')) -}}
        {%- if m.get('tool_calls') -%}
            {{- render_tool_calls(m['tool_calls']) -}}
        {%- endif -%}
        {{- '<｜end▁of▁sentence｜>' -}}
    {%- elif role == 'tool' -%}
        {{- '<｜User｜><｜DSML｜function_response>' ~ render_content(m.get('content')) ~ '</｜DSML｜function_response>' -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<｜Assistant｜>' -}}
    {%- if budget > 0 -%}
        {{- '<think>' -}}
    {%- else -%}
        {{- '<think></think>' -}}
    {%- endif -%}
{%- endif -%}
)jinja";

}  // namespace

const text::ChatDialect& chat_dialect() noexcept {
    static constexpr text::ChatDialect k_dialect{
        .name = "deepseek41",
        .framing = text::ChatFraming::inline_tags,
        .effort_policy = text::EffortPolicy::passthrough,
        .strip_generation_tags = true,
        .require_template = false,
        .add_generation_prompt = true,
        .normalize_content_parts = true,
        .trim_stream_text = true,
        .probe_token = k_user_token,
        .probe_token_alt = k_assistant_token,
        .turn_open = {},
        .turn_close = {},
        .text_channel = {},
        .thinking_channel = {},
        .tool_json_channel = {},
        .tool_text_channel = {},
        .tool_error_channel = {},
        .think_open = k_think_open,
        .think_close = k_think_close,
        .tool_open = k_dsml_calls_open,
        .tool_close = k_dsml_calls_close,
        .required_stops = {k_eos_token},
        .optional_stops = {},
        .grammar_hard_stops = {},
        .image_placeholder = k_image_placeholder,
        .fallback_image_placeholder_id = k_image_token_id,
        .fallback_template = k_deepseek_default_template,
        .tag_tools = {
            .invoke_open = k_dsml_invoke_open,
            .invoke_name_close = k_dsml_invoke_name_close,
            .invoke_close = k_dsml_invoke_close,
            .param_open = k_dsml_param_open,
            .param_name_close = k_dsml_param_name_close,
            .param_close = k_dsml_param_close,
            .param_string_true_attr = k_dsml_param_str_true,
            .param_string_false_attr = k_dsml_param_str_false,
        },
        .tool_framing = text::ToolFraming::inline_xml,
    };
    return k_dialect;
}

}  // namespace seppia::models::deepseek
