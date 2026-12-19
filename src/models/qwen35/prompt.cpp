#include "models/qwen35/prompt.h"

namespace seppia::models::qwen35 {
namespace {

inline constexpr std::string_view k_default_template = R"jinja({%- macro render_content(content) -%}
    {%- if content is string -%}
        {{- content -}}
    {%- elif content is iterable and content is not mapping -%}
        {%- for item in content -%}
            {%- if item is string -%}
                {{- item -}}
            {%- elif item.get('type') == 'text' -%}
                {{- item.get('text', '') | default('', true) -}}
            {%- elif item.get('type') in ('image', 'image_url') -%}
                {{- '<|vision_start|><|image_pad|><|vision_end|>' -}}
            {%- elif item.get('type') in ('video', 'video_url') -%}
                {{- '<|vision_start|><|video_pad|><|vision_end|>' -}}
            {%- else -%}
                {{- raise_exception('Unexpected content part type ' ~ item.get('type')) -}}
            {%- endif -%}
        {%- endfor -%}
    {%- elif content is not none -%}
        {{- content | tojson -}}
    {%- endif -%}
{%- endmacro -%}
{%- macro render_tools(tools) -%}
    {{- '# Tools\n\nYou have access to the following functions:\n\n<tools>\n' -}}
    {%- for tool in tools -%}
        {{- tool | tojson ~ '\n' -}}
    {%- endfor -%}
    {{- '</tools>\n\nIf you choose to call a function ONLY reply in the following format:\n' -}}
    {{- '<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n</tool_call>' -}}
{%- endmacro -%}
{%- set enable_thinking = enable_thinking | default(true) -%}
{%- if tools -%}
    {{- '<|im_start|>system\n' -}}
    {%- if messages and messages[0].get('role') == 'system' -%}
        {{- render_content(messages[0].get('content')) ~ '\n\n' -}}
    {%- endif -%}
    {{- render_tools(tools) ~ '<|im_end|>\n' -}}
{%- elif messages and messages[0].get('role') == 'system' -%}
    {{- '<|im_start|>system\n' ~ render_content(messages[0].get('content')) ~ '<|im_end|>\n' -}}
{%- endif -%}
{%- for message in messages -%}
    {%- set role = 'system' if message.get('role') == 'developer' else message.get('role') -%}
    {%- if loop.first and role == 'system' -%}
    {%- elif role in ('system', 'user') -%}
        {{- '<|im_start|>' ~ role ~ '\n' ~ render_content(message.get('content')) ~ '<|im_end|>\n' -}}
    {%- elif role == 'assistant' -%}
        {%- set reasoning = message.get('reasoning_content') or message.get('reasoning') or '' -%}
        {%- set content = render_content(message.get('content')) -%}
        {{- '<|im_start|>assistant\n' -}}
        {%- if reasoning -%}
            {{- '<think>\n' ~ reasoning ~ '\n</think>\n\n' -}}
        {%- endif -%}
        {{- content -}}
        {%- for tc in message.get('tool_calls') or [] -%}
            {%- set fn = tc.function if tc.function is mapping else tc -%}
            {{- '\n<tool_call>\n<function=' ~ fn.get('name', '') ~ '>\n' -}}
            {%- if fn.get('arguments') is mapping -%}
                {%- for k, v in fn.arguments | items -%}
                    {{- '<parameter=' ~ k ~ '>\n' ~ (v if v is string else v | tojson) ~ '\n</parameter>\n' -}}
                {%- endfor -%}
            {%- elif fn.get('arguments') is string and (fn.get('arguments') | trim) != '' -%}
                {{- fn.get('arguments') ~ '\n' -}}
            {%- endif -%}
            {{- '</function>\n</tool_call>' -}}
        {%- endfor -%}
        {{- '<|im_end|>\n' -}}
    {%- elif role == 'tool' -%}
        {{- '<|im_start|>user\n<tool_response>\n' ~ render_content(message.get('content')) ~ '\n</tool_response><|im_end|>\n' -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n' -}}
    {%- if enable_thinking is false -%}
        {{- '<think>\n\n</think>\n\n' -}}
    {%- else -%}
        {{- '<think>\n' -}}
    {%- endif -%}
{%- endif -%}
)jinja";

}  // namespace

const text::ChatDialect& chat_dialect() noexcept {
    static constexpr text::ChatDialect k_dialect{
        .name = "chatml",
        .framing = text::ChatFraming::inline_tags,
        .effort_policy = text::EffortPolicy::passthrough,
        .strip_generation_tags = true,
        .require_template = true,
        .add_generation_prompt = true,
        .normalize_content_parts = true,
        .trim_stream_text = true,
        .probe_token = k_im_start,
        .probe_token_alt = k_im_end,
        .turn_open = {},
        .turn_close = {},
        .text_channel = {},
        .thinking_channel = {},
        .tool_json_channel = {},
        .tool_text_channel = {},
        .tool_error_channel = {},
        .think_open = k_think_open,
        .think_close = k_think_close,
        .tool_open = k_tool_open,
        .tool_close = k_tool_close,
        .required_stops = {k_im_end},
        .optional_stops = {k_endoftext},
        .grammar_hard_stops = {},
        .image_placeholder = k_image_pad,
        .fallback_image_placeholder_id = k_image_placeholder_token_id,
        .fallback_template = k_default_template,
        .tag_tools = {
            .invoke_open = "<function=",
            .invoke_name_close = ">",
            .invoke_close = "</function>",
            .param_open = "<parameter=",
            .param_name_close = ">",
            .param_close = "</parameter>",
            .param_string_true_attr = {},
            .param_string_false_attr = {},
        },
    };
    return k_dialect;
}

}  // namespace seppia::models::qwen35
