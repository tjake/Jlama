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
package com.github.tjake.jlama.util;

import com.fasterxml.jackson.databind.JsonNode;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.Assert;
import org.junit.Test;

public class JsonSupportTest {

    @Test
    public void serializesWithJlamaPrettyPrinter() throws Exception {
        Map<String, Object> value = new LinkedHashMap<>();
        value.put("name", "jlama");
        value.put("values", List.of(1, 2));

        String json = JsonSupport.toJson(value);
        JsonNode parsed = JsonSupport.om.readTree(json);

        Assert.assertEquals("jlama", parsed.get("name").asText());
        Assert.assertEquals(List.of(1, 2), JsonSupport.om.convertValue(parsed.get("values"), List.class));
        Assert.assertTrue(json.contains(": "));
        Assert.assertSame(JsonSupport.JlamaPrettyPrinter.INSTANCE, JsonSupport.JlamaPrettyPrinter.INSTANCE.createInstance());
    }

    @Test
    public void wrapsSerializationFailures() {
        try {
            JsonSupport.toJson(new ThrowingValue());
            Assert.fail("Expected serialization failure");
        } catch (RuntimeException expected) {
            Assert.assertNotNull(expected.getCause());
        }
    }

    @Test
    public void mapperAcceptsCaseInsensitiveEnumsAndUnknownProperties() throws Exception {
        Settings settings = JsonSupport.om.readValue(
            "{\"mode\":\"fast\",\"value\":7,\"unknown\":true} trailing text",
            Settings.class
        );

        Assert.assertEquals(Mode.FAST, settings.mode);
        Assert.assertEquals(7, settings.value);
    }

    @Test
    public void extractsObjectsAndArraysFromSurroundingText() {
        String text = "prefix {\"outer\":{\"value\":1}} middle [true,{\"value\":2}] suffix";

        Assert.assertEquals(
            List.of("{\"outer\":{\"value\":1}}", "[true,{\"value\":2}]"),
            JsonSupport.extractJsonFromString(text)
        );
    }

    @Test
    public void skipsMalformedCandidatesAndHandlesEmptyInput() {
        Assert.assertEquals(List.of("{\"valid\":2}"), JsonSupport.extractJsonFromString("bad {broken} then {\"valid\":2}"));
        Assert.assertTrue(JsonSupport.extractJsonFromString("").isEmpty());
        Assert.assertTrue(JsonSupport.extractJsonFromString(null).isEmpty());
        Assert.assertTrue(JsonSupport.extractJsonFromString("no JSON here").isEmpty());
    }

    private enum Mode {
        FAST
    }

    public static class Settings {
        public Mode mode;
        public int value;
    }

    public static class ThrowingValue {
        public String getValue() {
            throw new IllegalStateException("serialization failure");
        }
    }
}
