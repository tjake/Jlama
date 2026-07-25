/*
 * Copyright 2024 T Jake Luciani
 *
 * The Jlama Project licenses this file to you under the Apache License,
 * version 2.0 (the "License"); you may not use this file except in compliance
 * with the License. You may obtain a copy of the License at:
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package com.github.tjake.jlama.safetensors.prompt;

import com.fasterxml.jackson.databind.JsonNode;
import com.github.tjake.jlama.safetensors.tokenizer.TokenizerModel;
import com.github.tjake.jlama.util.JsonSupport;
import java.util.List;
import java.util.Map;
import org.junit.Assert;
import org.junit.Test;

public class PromptClassesTest {

    @Test
    public void buildsFunctionsParametersAndTools() throws Exception {
        Function function = Function.builder()
            .name("lookup")
            .description("Find a record")
            .addParameter("query", "string", "Search text", true)
            .addParameter("limit", Map.of("type", "integer"), false)
            .build();

        Assert.assertEquals("lookup", function.getName());
        Assert.assertEquals("Find a record", function.getDescription());
        Assert.assertEquals("lookup", function.get(Function.JSON_PROPERTY_NAME));
        Assert.assertEquals("object", function.getParameters().getType());
        Assert.assertEquals(
            Map.of(
                "type", "object",
                "properties",
                Map.of(
                    "query", Map.of("type", "string", "description", "Search text"),
                    "limit", Map.of("type", "integer")
                ),
                "required",
                List.of("query")
            ),
            function.getParameters().getProperties()
        );
        Assert.assertEquals(List.of("query"), function.getParameters().getRequired());

        Tool tool = Tool.from(function);
        Assert.assertEquals("function", tool.getType());
        Assert.assertSame(function, tool.getFunction());

        JsonNode json = JsonSupport.om.readTree(JsonSupport.toJson(tool));
        Assert.assertEquals("function", json.get("type").asText());
        Assert.assertEquals("lookup", json.get("function").get("name").asText());
        Assert.assertEquals("query", json.get("function").get("parameters").get("required").get(0).asText());
    }

    @Test
    public void validatesFunctionNamesAndSupportsExplicitParameterMaps() {
        try {
            Function.builder().description("missing name").build();
            Assert.fail("Expected a function without a name to be rejected");
        } catch (NullPointerException expected) {
            Assert.assertEquals("name is required", expected.getMessage());
        }

        Parameters parameters = new Parameters(Map.of("value", Map.of("type", "number")));
        Assert.assertEquals("object", parameters.getType());
        Assert.assertEquals(
            Map.of("type", "object", "properties", Map.of("value", Map.of("type", "number"))),
            parameters.getProperties()
        );
        Assert.assertNull(parameters.getRequired());
    }

    @Test
    public void representsToolCallsAndResults() throws Exception {
        Map<String, Object> arguments = Map.of("query", "jlama");
        ToolCall callWithoutId = new ToolCall("lookup", arguments);
        ToolCall call = new ToolCall("lookup", "call-1", arguments);

        Assert.assertEquals("lookup", call.getName());
        Assert.assertEquals(arguments, call.getParameters());
        Assert.assertNull(callWithoutId.getId());
        callWithoutId.setId("call-1");
        Assert.assertEquals("call-1", callWithoutId.getId());
        Assert.assertEquals(call, callWithoutId);
        Assert.assertEquals(call.hashCode(), callWithoutId.hashCode());
        Assert.assertNotEquals(call, new ToolCall("other", "call-1", arguments));
        Assert.assertNotEquals(null, call);

        ToolResult result = ToolResult.from("lookup", "call-1", Map.of("count", 1));
        Assert.assertEquals("lookup", result.getName());
        Assert.assertEquals("call-1", result.getToolCallId());
        Assert.assertEquals(Map.of("count", 1), result.getResult());
        Assert.assertEquals(Map.of("content", Map.of("result", Map.of("count", 1))), result.toJson());

        JsonNode json = JsonSupport.om.readTree(JsonSupport.toJson(call));
        Assert.assertEquals("lookup", json.get("name").asText());
        Assert.assertEquals("jlama", json.get("parameters").get("query").asText());
    }

    @Test
    public void rendersPromptMessagesAndTracksTools() {
        TokenizerModel model = tokenizerModel("{{ messages[0]['role'] }}:{{ messages[0]['content'] }}{% if add_generation_prompt %}|assistant{% endif %}");
        PromptSupport support = new PromptSupport(model);

        PromptContext context = support.builder().addUserMessage("hello").build();

        Assert.assertEquals("user:hello|assistant", context.getPrompt());
        Assert.assertFalse(context.hasTools());
        Assert.assertTrue(context.getTools().isEmpty());

        Function function = Function.builder().name("lookup").build();
        Tool tool = Tool.from(function);
        PromptContext withTools = support.builder().addUserMessage("hello").build(tool);
        Assert.assertTrue(withTools.hasTools());
        Assert.assertEquals(List.of(tool), withTools.getTools().orElseThrow());
        Assert.assertTrue(withTools.toString().contains("hello"));
    }

    @Test
    public void rendersToolCallsResultsAndCanStripTemplatePreamble() {
        String template =
            "PRE{% for message in messages %}{{ message['role'] }}:{{ message['content'] }}"
                + "{% if message['tool_calls'] %}|{{ message['tool_calls'][0].function.name }}"
                + "|{{ message['tool_calls'][0].function.arguments['query'] }}{% endif %}"
                + "{% if message['tool_call_id'] %}|{{ message['tool_call_id'] }}{% endif %};{% endfor %}";
        PromptSupport support = new PromptSupport(tokenizerModel(template));

        ToolCall call = new ToolCall("lookup", "call-1", Map.of("query", "jlama"));
        PromptContext context = support.builder()
            .addToolCall(call)
            .addToolResult(ToolResult.from("lookup", "call-1", "found"))
            .stripPreamble()
            .build();

        Assert.assertEquals(
            "tool_call:|lookup|jlama|call-1;tool:{content={result=found}}|call-1;",
            context.getPrompt()
        );

        PromptContext plain = PromptContext.of("plain");
        Assert.assertEquals("plain", plain.getPrompt());
        Assert.assertFalse(plain.hasTools());
        Assert.assertFalse(plain.getTools().isPresent());
    }

    @Test
    public void rejectsEmptyMessagesAndUnavailableTemplates() {
        TokenizerModel model = tokenizerModel("{{ messages[0]['content'] }}");
        PromptSupport support = new PromptSupport(model);

        try {
            support.builder().build();
            Assert.fail("Expected an empty message list to be rejected");
        } catch (IllegalArgumentException expected) {
            Assert.assertEquals("No messages to generate prompt", expected.getMessage());
        }

        TokenizerModel withoutTemplate = new TokenizerModel("BPE", "<unk>", false, false, Map.of(), false, List.of());
        try {
            new PromptSupport(withoutTemplate).builder().addSystemMessage("hello").build();
            Assert.fail("Expected unavailable prompt templates to be rejected");
        } catch (UnsupportedOperationException expected) {
            Assert.assertEquals("Prompt templates are not available for this model", expected.getMessage());
        }
    }

    private static TokenizerModel tokenizerModel(String template) {
        TokenizerModel model = new TokenizerModel("BPE", "<unk>", false, false, Map.of(), false, List.of());
        model.setPromptTemplates(Map.of("default", template));
        model.setEosToken("<eos>");
        return model;
    }
}
