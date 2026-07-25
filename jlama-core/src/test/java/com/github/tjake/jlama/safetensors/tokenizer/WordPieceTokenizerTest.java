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

import com.github.tjake.jlama.util.JsonSupport;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.Assert;
import org.junit.Test;

public class WordPieceTokenizerTest {

    @Test
    public void tokenizesPunctuationAndWordPieceSubwords() throws Exception {
        WordPieceTokenizer tokenizer = newTokenizer(false);

        Assert.assertEquals(
            List.of("[CLS]", "hello", ",", "world", "##s", "[SEP]"),
            tokenizer.tokenize("  Hello, worlds  ")
        );
        Assert.assertArrayEquals(new long[] { 101, 1, 2, 3, 4, 102 }, tokenizer.encode("Hello, worlds"));
    }

    @Test
    public void handlesUnknownWordsLongWordsAndCleanText() throws Exception {
        WordPieceTokenizer tokenizer = newTokenizer(false);

        Assert.assertEquals(
            List.of("[CLS]", "hello", "[UNK]", "[SEP]"),
            tokenizer.tokenize("HELLO\tmissing\u0000")
        );

        String longWord = "a".repeat(201);
        Assert.assertEquals(List.of("[CLS]", "[UNK]", "[SEP]"), tokenizer.tokenize(longWord));
        Assert.assertEquals("abc   d", tokenizer.cleanText("a\u0000b\ufffdc\t\n\u2003d"));
    }

    @Test
    public void decodesTokensAndSequences() throws Exception {
        WordPieceTokenizer tokenizer = newTokenizer(false);

        Assert.assertEquals(" [CLS]", tokenizer.decode(101));
        Assert.assertEquals("s", tokenizer.decode(4));
        Assert.assertEquals("[CLS] hello , worlds [SEP]", tokenizer.decode(new long[] { 101, 1, 2, 3, 4, 102 }));
    }

    @Test
    public void exposesConfiguredPromptSupportAndModel() throws Exception {
        WordPieceTokenizer tokenizer = newTokenizer(true);

        Assert.assertTrue(tokenizer.promptSupport().isPresent());
        Assert.assertEquals("</s>", tokenizer.getModel().eosToken());
        Assert.assertEquals("<s>", tokenizer.getModel().bosToken());
        Assert.assertEquals("WordPiece", tokenizer.getModel().type);
    }

    @Test
    public void splitsPunctuationAndIdentifiesControlCharacters() throws Exception {
        WordPieceTokenizer tokenizer = newTokenizer(false);

        Assert.assertEquals(List.of("hello", ",", "world", "!"), tokenizer.splitByPunctuation("hello,world!").toList());
        Assert.assertTrue(WordPieceTokenizer.isPunctuation((int) ','));
        Assert.assertTrue(WordPieceTokenizer.isPunctuation(0x2014));
        Assert.assertFalse(WordPieceTokenizer.isPunctuation((int) 'a'));
        Assert.assertTrue(WordPieceTokenizer.isControl(1));
        Assert.assertFalse(WordPieceTokenizer.isControl((int) '\t'));
        Assert.assertEquals("hello world", tokenizer.preProcess("  HELLO\tWORLD  "));
    }

    @Test
    public void rejectsMissingAndWrongTokenizerModels() throws Exception {
        Path missing = Files.createTempDirectory("wordpiece-missing-");
        try {
            new WordPieceTokenizer(missing);
            Assert.fail("Expected a missing tokenizer file to be rejected");
        } catch (IllegalArgumentException expected) {
            Assert.assertTrue(expected.getMessage().contains("No tokenizer.json found"));
        }

        Path wrongType = Files.createTempDirectory("wordpiece-wrong-type-");
        writeTokenizerJson(wrongType, "BPE", false);
        try {
            new WordPieceTokenizer(wrongType);
            Assert.fail("Expected an incompatible tokenizer type to be rejected");
        } catch (IllegalArgumentException expected) {
            Assert.assertEquals("Invalid model type: BPE", expected.getMessage());
        }
    }

    private static WordPieceTokenizer newTokenizer(boolean withPromptTemplate) throws Exception {
        Path root = Files.createTempDirectory("wordpiece-tokenizer-");
        writeTokenizerJson(root, "WordPiece", withPromptTemplate);
        return new WordPieceTokenizer(root);
    }

    private static void writeTokenizerJson(Path root, String type, boolean withPromptTemplate) throws Exception {
        Map<String, Long> vocab = new LinkedHashMap<>();
        vocab.put("[UNK]", 0L);
        vocab.put("hello", 1L);
        vocab.put(",", 2L);
        vocab.put("world", 3L);
        vocab.put("##s", 4L);
        vocab.put("[CLS]", 101L);
        vocab.put("[SEP]", 102L);

        Map<String, Object> model = new LinkedHashMap<>();
        model.put("type", type);
        model.put("unk_token", "[UNK]");
        model.put("fuse_unk", false);
        model.put("byte_fallback", false);
        model.put("vocab", vocab);

        Map<String, Object> document = new LinkedHashMap<>();
        document.put("model", model);
        if (withPromptTemplate) {
            Files.write(
                root.resolve("tokenizer_config.json"),
                JsonSupport.om.writeValueAsBytes(
                    Map.of("chat_template", "{{ messages[0]['content'] }}", "eos_token", "</s>", "bos_token", "<s>")
                )
            );
        }
        Files.write(root.resolve("tokenizer.json"), JsonSupport.om.writeValueAsBytes(document));
    }
}
