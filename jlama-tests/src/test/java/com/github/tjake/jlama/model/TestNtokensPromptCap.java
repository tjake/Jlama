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
package com.github.tjake.jlama.model;

import com.github.tjake.jlama.model.functions.EmbedInput;
import com.github.tjake.jlama.model.functions.Generator;
import com.github.tjake.jlama.model.functions.SampleOutput;
import com.github.tjake.jlama.safetensors.DType;
import com.github.tjake.jlama.safetensors.prompt.PromptContext;
import com.github.tjake.jlama.safetensors.prompt.PromptSupport;
import com.github.tjake.jlama.safetensors.tokenizer.Tokenizer;
import com.github.tjake.jlama.safetensors.tokenizer.TokenizerModel;
import com.github.tjake.jlama.tensor.AbstractTensor;
import com.github.tjake.jlama.tensor.KvBufferCache;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;
import java.util.function.Consumer;
import org.junit.Assert;
import org.junit.Test;

/**
 * ntokens is max tokens to generate; prompt length is limited only by contextLength (#167).
 */
public class TestNtokensPromptCap {

    @Test
    public void promptLongerThanNtokensIsAllowedWithinContext() {
        int contextLength = 2048;
        int promptTokens = 100;
        int ntokens = 50; // smaller than prompt — previously threw "Prompt exceeds max tokens"

        StubGenModel model = new StubGenModel(contextLength, promptTokens);
        Generator.Response response = model.generate(
            UUID.randomUUID(),
            PromptContext.of("ignored"),
            0.0f,
            ntokens,
            (s, f) -> {}
        );

        Assert.assertNotNull(response);
        Assert.assertTrue(response.promptTokens >= promptTokens);
    }

    @Test
    public void promptExceedingContextIsRejected() {
        int contextLength = 128;
        int promptTokens = 200;
        StubGenModel model = new StubGenModel(contextLength, promptTokens);

        try {
            model.generate(UUID.randomUUID(), PromptContext.of("ignored"), 0.0f, 256, (s, f) -> {});
            Assert.fail("expected IllegalArgumentException when prompt exceeds contextLength");
        } catch (IllegalArgumentException e) {
            Assert.assertTrue(e.getMessage().contains("Prompt exceeds max tokens"));
        }
    }

    /** Minimal model that stubs forward/sample so generate() can exercise the prompt check. */
    static final class StubGenModel extends AbstractModel {
        private final int eosId;

        StubGenModel(int contextLength, int encodeLength) {
            super(
                InferenceType.FULL_GENERATION,
                new Mocks.MockConfig(contextLength, 64, 64, 4, 1, 1e-5f),
                new Mocks.MockWeightLoader(),
                new FixedLengthTokenizer(encodeLength),
                DType.F32,
                DType.F32,
                Optional.empty()
            );
            this.eosId = getConfig().eosTokens.get(0);
        }

        @Override
        public ModelSupport.ModelType getModelType() {
            return ModelSupport.getModelType("LLAMA");
        }

        @Override
        protected EmbedInput loadInputWeights() {
            return null;
        }

        @Override
        protected TransformerBlock[] loadTransformerBlockWeights() {
            return new TransformerBlock[0];
        }

        @Override
        protected SampleOutput loadOutputWeights() {
            return null;
        }

        @Override
        public AbstractTensor batchForward(
            int[] token_ids,
            int startPos,
            KvBufferCache.KvBuffer kvbuf,
            Optional<Consumer<List<AbstractTensor>>> tensorReducer
        ) {
            // shape first dim must be >= 1 for slice(last) in generate()
            return makeDenseTensor(1, getConfig().embeddingLength);
        }

        @Override
        protected AbstractTensor forward(int token_id, int pos, KvBufferCache.KvBuffer kvbuf) {
            return makeDenseTensor(1, getConfig().embeddingLength);
        }

        @Override
        public int sample(AbstractTensor output, float temperature, float uniformSample, AbstractTensor logits) {
            // stop immediately so the test does not run a long generation loop
            return eosId;
        }
    }

    static final class FixedLengthTokenizer implements Tokenizer {
        private final int length;
        private final TokenizerModel model;

        FixedLengthTokenizer(int length) {
            this.length = length;
            this.model = new TokenizerModel(
                "BPE",
                "<unk>",
                false,
                false,
                Map.of("<unk>", 0L, "a", 1L),
                false,
                Collections.emptyList()
            );
        }

        @Override
        public List<String> tokenize(String sentence) {
            return Collections.emptyList();
        }

        @Override
        public long[] encode(String sentence) {
            long[] ids = new long[length];
            // avoid bosToken (1) as first id so encode length is preserved
            for (int i = 0; i < length; i++) {
                ids[i] = 3;
            }
            return ids;
        }

        @Override
        public String decode(long id) {
            return "x";
        }

        @Override
        public String decode(long[] ids) {
            return "x";
        }

        @Override
        public Optional<PromptSupport> promptSupport() {
            return Optional.empty();
        }

        @Override
        public TokenizerModel getModel() {
            return model;
        }
    }
}
