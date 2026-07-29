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
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 */
package com.github.tjake.jlama.safetensors.tokenizer;

import com.fasterxml.jackson.databind.ObjectMapper;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;

public class TestTokenizerModel {
    private static final ObjectMapper om = new ObjectMapper();

    @Test
    public void testDeserializeMapVocab() throws Exception {
        String json = "{\n" +
            "  \"type\": \"WordPiece\",\n" +
            "  \"unk_token\": \"[UNK]\",\n" +
            "  \"vocab\": {\n" +
            "    \"[PAD]\": 0,\n" +
            "    \"[UNK]\": 1,\n" +
            "    \"[CLS]\": 2\n" +
            "  }\n" +
            "}";

        TokenizerModel model = om.readValue(json, TokenizerModel.class);
        Assertions.assertNotNull(model);
        Assertions.assertEquals("WordPiece", model.type);
        Assertions.assertEquals("[UNK]", model.unkToken);
        Assertions.assertEquals(3, model.vocabLookup.size());
        Assertions.assertEquals(Long.valueOf(0), model.vocabLookup.get("[PAD]"));
        Assertions.assertEquals(Long.valueOf(1), model.vocabLookup.get("[UNK]"));
        Assertions.assertEquals(Long.valueOf(2), model.vocabLookup.get("[CLS]"));
    }

    @Test
    public void testDeserializeArrayOfArraysVocab() throws Exception {
        String json = "{\n" +
            "  \"type\": \"WordPiece\",\n" +
            "  \"unk_token\": \"[UNK]\",\n" +
            "  \"vocab\": [\n" +
            "    [\"[PAD]\", 0],\n" +
            "    [\"[UNK]\", 1],\n" +
            "    [\"[CLS]\", 2]\n" +
            "  ]\n" +
            "}";

        TokenizerModel model = om.readValue(json, TokenizerModel.class);
        Assertions.assertNotNull(model);
        Assertions.assertEquals("WordPiece", model.type);
        Assertions.assertEquals("[UNK]", model.unkToken);
        Assertions.assertEquals(3, model.vocabLookup.size());
        Assertions.assertEquals(Long.valueOf(0), model.vocabLookup.get("[PAD]"));
        Assertions.assertEquals(Long.valueOf(1), model.vocabLookup.get("[UNK]"));
        Assertions.assertEquals(Long.valueOf(2), model.vocabLookup.get("[CLS]"));
    }
}
