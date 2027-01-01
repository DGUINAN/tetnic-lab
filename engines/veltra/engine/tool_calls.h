// OpenAI tool calling for the chat server: the request's tools and assistant history in, the reply's
// reasoning / answer / <tool_call> blocks out (the Qwen3-Coder XML call format the Qwen4 template asks for).
#pragma once
#include <string>
#include <string_view>
#include <vector>

#include "engine.h"   // ChatMessage, ChatOptions
#include "json.h"

namespace lb {

// Python json.dumps(v, ensure_ascii=False): what a chat template's `tojson` prints.
std::string py_json(const json::Value& v);

struct ToolSchema {
    std::string name;
    json::Value properties;   // function.parameters.properties: types the reply's argument values
};

// "tools" -> co->tools (one JSON text each) and *schemas; "reasoning_effort" -> co->reasoning_effort. Error text or "".
std::string read_chat_tools(const json::Value& root, ChatOptions* co, std::vector<ToolSchema>* schemas);
// An assistant message's reasoning_content (or reasoning) and tool_calls -> m. Error text or "".
std::string read_message_tool_calls(const json::Value& msg, ChatMessage* m);

// Splits a streamed reply into reasoning (while the prompt's <think> block is open), answer text and, with tools,
// everything from the first "<tool_call>" on. Holds back only text that may still turn into one of those tags.
class ReplySplitter {
public:
    ReplySplitter(bool in_think, bool tools) : state_(in_think ? State::Think : State::Answer), tools_(tools) {}
    struct Out { std::string reasoning, content; };
    Out push(std::string_view piece);
    Out finish();   // end of generation: releases what was held back
    const std::string& tool_text() const { return tool_; }

private:
    enum class State { Think, Answer, Tool };
    void drain(Out& o, bool final);
    State state_;
    bool tools_;
    bool answer_started_ = false;
    std::string pend_, tool_;
};

struct ParsedToolCall {
    std::string name;
    std::string arguments;   // JSON object text
};
// The calls in ReplySplitter::tool_text(): <tool_call><function=NAME><parameter=K>V</parameter>...</function></tool_call>
// (also the JSON form {"name", "arguments"}). A value is a string unless its schema type says otherwise and it parses as JSON.
std::vector<ParsedToolCall> parse_tool_calls(const std::string& text, const std::vector<ToolSchema>& schemas);

int tool_calls_selftest(std::string* report);

}  // namespace lb
