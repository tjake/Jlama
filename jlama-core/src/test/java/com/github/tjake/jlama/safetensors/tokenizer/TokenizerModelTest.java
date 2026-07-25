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

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.junit.Assert;
import org.junit.Test;

public class TokenizerModelTest {

    @Test
    public void constructsModelAndParsesMergeDefinitions() {
        List<Object> merges = new ArrayList<>();
        merges.add("a b");
        merges.add(List.of("c", "d"));

        TokenizerModel model = new TokenizerModel(
            "BPE",
            "<unk>",
            true,
            false,
            Map.of("<unk>", 0L, "a", 1L),
            true,
            merges
        );

        Assert.assertEquals("BPE", model.type);
        Assert.assertEquals("<unk>", model.unkToken);
        Assert.assertTrue(model.fuseUnk);
        Assert.assertFalse(model.byteFallback);
        Assert.assertTrue(model.ignoreMerges());
        Assert.assertEquals(Map.of("a b", 0L, "c d", 1L), model.merges);
        Assert.assertEquals(Long.valueOf(1), model.vocabLookup.get("a"));
    }

    @Test
    public void rejectsInvalidMergeDefinitions() {
        try {
            new TokenizerModel("BPE", "<unk>", false, false, Map.of(), false, List.of(42));
            Assert.fail("Expected an invalid merge definition to be rejected");
        } catch (IllegalArgumentException expected) {
            Assert.assertEquals("Invalid merge format: 42", expected.getMessage());
        }
    }

    @Test
    public void configuresAddedAndSpecialTokens() {
        TokenizerModel model = model();
        List<Map<String, Object>> addedTokens = List.of(
            Map.of("content", "<special>", "id", 10, "special", true),
            Map.of("content", "<ordinary>", "id", 11, "special", false)
        );

        model.setAddedTokens(addedTokens);

        Assert.assertEquals(Map.of("<special>", 10L, "<ordinary>", 11L), model.addedTokens());
        Assert.assertEquals(Long.valueOf(10), model.vocabLookup.get("<special>"));
        Assert.assertTrue(model.isSpecialToken(10));
        Assert.assertTrue(model.isSpecialToken("<special>"));
        Assert.assertFalse(model.isSpecialToken(11));
        Assert.assertFalse(model.isSpecialToken("<ordinary>"));
        Assert.assertArrayEquals(
            new String[] { "hello", "<special>", "world", "<ordinary>", "!" },
            TokenizerModel.split(model.addedTokenPattern(), "hello<special>world<ordinary>!", 0, true)
        );

        try {
            model.addedTokens().put("new", 12L);
            Assert.fail("Expected added tokens to be immutable after configuration");
        } catch (UnsupportedOperationException expected) {
            // Expected.
        }
    }

    @Test
    public void configuresPromptTokensAndTokenizerComponents() {
        TokenizerModel model = model();
        TokenizerModel.PreTokenizer preTokenizer = new TokenizerModel.PreTokenizer("MetaSpace", "▁", "first", null);
        TokenizerModel.Normalizer normalizer = new TokenizerModel.Normalizer("Sequence", List.of());

        model.setPreTokenizer(preTokenizer);
        model.setNormalizer(normalizer);
        model.setLegacy(false);
        model.setPromptTemplates(Map.of("default", "use TOOLS here"));
        model.setEosToken("</s>");
        model.setBosToken("<s>");

        Assert.assertSame(preTokenizer, model.preTokenizer());
        Assert.assertSame(normalizer, model.normalizer());
        Assert.assertFalse(model.isLegacy());
        Assert.assertEquals(Map.of("default", "use TOOLS here"), model.promptTemplates().orElseThrow());
        Assert.assertTrue(model.hasToolSupport());
        Assert.assertEquals("</s>", model.eosToken());
        Assert.assertEquals("<s>", model.bosToken());
    }

    @Test
    public void normalizesConfiguredSequence() {
        TokenizerModel.Normalizer normalizer = new TokenizerModel.Normalizer(
            "Sequence",
            List.of(
                new TokenizerModel.NormalizerItem("Prepend", "prefix:", null, null),
                new TokenizerModel.NormalizerItem("Replace", null, Map.of("String", "_"), "-"),
                new TokenizerModel.NormalizerItem("NFKC", null, null, null)
            )
        );

        Assert.assertEquals("prefix:A-B", normalizer.normalize("Ａ_Ｂ"));
        Assert.assertEquals("unchanged", new TokenizerModel.Normalizer("Any", null).normalize("unchanged"));
    }

    @Test
    public void rejectsInvalidNormalizerTypes() {
        try {
            new TokenizerModel.Normalizer(
                "NotASequence",
                List.of(new TokenizerModel.NormalizerItem("Prepend", "x", null, null))
            ).normalize("value");
            Assert.fail("Expected an invalid normalizer type to be rejected");
        } catch (IllegalArgumentException expected) {
            Assert.assertEquals("Invalid normalizer type: NotASequence", expected.getMessage());
        }

        try {
            new TokenizerModel.NormalizerItem("Unknown", null, null, null).normalize("value");
            Assert.fail("Expected an invalid normalizer item to be rejected");
        } catch (IllegalArgumentException expected) {
            Assert.assertEquals("Invalid normalizer type: Unknown", expected.getMessage());
        }
    }

    @Test
    public void pretokenizesMetaSpaceAndSequences() {
        TokenizerModel.PreTokenizer metaSpace = new TokenizerModel.PreTokenizer("MetaSpace", "▁", "first", null);
        Assert.assertEquals(List.of("▁hello▁world"), metaSpace.pretokenize("hello  world"));

        TokenizerModel.PretokenizerItem digits = new TokenizerModel.PretokenizerItem(
            "Digits",
            null,
            null,
            null,
            true,
            null,
            null,
            null
        );
        TokenizerModel.PreTokenizer sequence = new TokenizerModel.PreTokenizer("Sequence", null, null, List.of(digits));
        Assert.assertEquals(List.of("abc", "123", "def"), sequence.pretokenize("abc123def"));
    }

    @Test
    public void pretokenizerItemsSupportSplitDigitsAndByteLevel() {
        TokenizerModel.PretokenizerItem split = new TokenizerModel.PretokenizerItem(
            "Split",
            new TokenizerModel.Pattern(","),
            "isolated",
            null,
            null,
            null,
            null,
            null
        );
        Assert.assertEquals(List.of("one", ",", "two"), split.pretokenize("one,two"));

        TokenizerModel.PretokenizerItem digits = new TokenizerModel.PretokenizerItem(
            "Digits",
            null,
            null,
            null,
            true,
            null,
            null,
            null
        );
        Assert.assertEquals(List.of("one", "123", "two"), digits.pretokenize("one123two"));

        TokenizerModel.PretokenizerItem byteLevel = new TokenizerModel.PretokenizerItem(
            "ByteLevel",
            null,
            null,
            null,
            null,
            null,
            null,
            true
        );
        Assert.assertEquals(List.of("plain"), byteLevel.pretokenize("plain"));

        try {
            new TokenizerModel.PretokenizerItem("Unknown", null, null, null, null, null, null, null).pretokenize("value");
            Assert.fail("Expected an invalid pre-tokenizer item to be rejected");
        } catch (IllegalArgumentException expected) {
            Assert.assertEquals("Invalid pre-tokenizer type: Unknown", expected.getMessage());
        }
    }

    @Test
    public void handlesSplitLimitsAndRegexPatterns() {
        java.util.regex.Pattern comma = java.util.regex.Pattern.compile(",");
        Assert.assertArrayEquals(new String[] { "a", "b" }, TokenizerModel.split(comma, "a,b,", 0, false));
        Assert.assertArrayEquals(new String[] { "a", ",", "b", "," }, TokenizerModel.split(comma, "a,b,", 0, true));
        Assert.assertArrayEquals(new String[] { "a", "b," }, TokenizerModel.split(comma, "a,b,", 2, false));
        Assert.assertArrayEquals(new String[] { "unchanged" }, TokenizerModel.split(comma, "unchanged", 0, true));
        Assert.assertEquals("\\d+", new TokenizerModel.Pattern("\\d+").regex.pattern());
    }

    private static TokenizerModel model() {
        return new TokenizerModel("BPE", "<unk>", false, false, new HashMap<>(), null, null);
    }
}
