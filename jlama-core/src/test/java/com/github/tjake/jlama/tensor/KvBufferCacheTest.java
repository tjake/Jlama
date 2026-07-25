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
package com.github.tjake.jlama.tensor;

import com.github.tjake.jlama.math.ActivationFunction;
import com.github.tjake.jlama.model.AbstractModel;
import com.github.tjake.jlama.model.DistributedContext;
import com.github.tjake.jlama.model.ModelSupport;
import com.github.tjake.jlama.model.TransformerBlock;
import com.github.tjake.jlama.model.functions.EmbedInput;
import com.github.tjake.jlama.model.functions.SampleOutput;
import com.github.tjake.jlama.safetensors.Config;
import com.github.tjake.jlama.safetensors.DType;
import com.github.tjake.jlama.safetensors.TensorInfo;
import com.github.tjake.jlama.safetensors.WeightLoader;
import java.io.IOError;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;
import java.util.stream.Stream;
import org.junit.After;
import org.junit.Assert;
import org.junit.Test;

public class KvBufferCacheTest {

    private static final int MAX_PAGE_SIZE = 65;
    private Path workingDirectory;

    @After
    public void removeWorkingDirectory() throws IOException {
        if (workingDirectory == null || !Files.exists(workingDirectory)) return;

        try (Stream<Path> files = Files.list(workingDirectory)) {
            files.forEach(path -> {
                try {
                    Files.deleteIfExists(path);
                } catch (IOException e) {
                    throw new RuntimeException(e);
                }
            });
        }
        Files.deleteIfExists(workingDirectory);
    }

    @Test
    public void cachesSessionsAndTracksContextPosition() {
        TestModel model = model(DType.F32, null);
        KvBufferCache cache = new KvBufferCache(model);
        UUID session = UUID.randomUUID();

        KvBufferCache.KvBuffer first = cache.getKvBuffer(session);
        Assert.assertSame(first, cache.getKvBuffer(session));
        Assert.assertNotSame(first, cache.getKvBuffer(UUID.randomUUID()));
        Assert.assertEquals(0, first.getCurrentContextPosition());

        first.setCurrentContextPosition(4);
        first.incrementContextPosition();
        Assert.assertEquals(5, first.getCurrentContextPosition());

        Assert.assertNotSame(first, cache.getEphemeralKvBuffer());
        put(first.getKeyTensorForPosition(0, 0), 6.0f);
        cache.close();
        Assert.assertNotSame(first, cache.getKvBuffer(session));
        cache.close();
    }

    @Test
    public void computesPageShapeAndRejectsPagesTooSmallForOneContext() {
        TestModel model = model(DType.F32, null);
        KvBufferCache cache = new KvBufferCache(model);
        KvBufferCache.KvBuffer buffer = cache.new KvBuffer(UUID.randomUUID(), MAX_PAGE_SIZE, true);

        KvBufferCache.KvPageContext pageContext = buffer.computePageSize(MAX_PAGE_SIZE);

        Assert.assertEquals(2, pageContext.numberOfLayerPages);
        Assert.assertEquals(5, pageContext.numberOfContextPages);
        Assert.assertEquals(2, pageContext.pageShape.dim(0));
        Assert.assertEquals(2, pageContext.pageShape.dim(1));
        Assert.assertEquals(1, pageContext.pageShape.dim(2));
        Assert.assertEquals(4, pageContext.pageShape.dim(3));

        try {
            buffer.computePageSize(32);
            Assert.fail("Expected a page smaller than one layer/context to be rejected");
        } catch (IllegalArgumentException expected) {}
        buffer.close();
    }

    @Test
    public void stopsSearchingWhenPageProductDeclines() {
        TestModel model = new TestModel(config(6), DType.F32);
        KvBufferCache cache = new KvBufferCache(model);
        KvBufferCache.KvBuffer buffer = cache.new KvBuffer(UUID.randomUUID(), 320, true);

        KvBufferCache.KvPageContext pageContext = buffer.computePageSize(320);

        Assert.assertEquals(2, pageContext.numberOfLayerPages);
        Assert.assertEquals(3, pageContext.numberOfContextPages);
        Assert.assertEquals(5, pageContext.pageShape.dim(0));
        Assert.assertEquals(2, pageContext.pageShape.dim(2));
        buffer.close();
    }

    @Test
    public void rejectsInvalidPageContextDimensions() {
        TestModel model = model(DType.F32, null);
        KvBufferCache cache = new KvBufferCache(model);
        UUID session = UUID.randomUUID();

        expectIllegalArgument(() -> cache.new KvPageContext(session, 0, 1, 1, 1));
        expectIllegalArgument(() -> cache.new KvPageContext(session, 1, 0, 1, 1));
        expectIllegalArgument(() -> cache.new KvPageContext(session, 1, 1, 0, 1));
        expectIllegalArgument(() -> cache.new KvPageContext(session, 1, 1, 1, 0));
    }

    @Test
    public void reportsPageStateAndClosesIdempotently() throws IOException {
        TestModel model = model(DType.F32, null);
        KvBufferCache cache = new KvBufferCache(model);
        KvBufferCache.KvBuffer buffer = cache.new KvBuffer(UUID.randomUUID(), MAX_PAGE_SIZE, true);
        KvBufferCache.KvBufferPage page = cache.new KvBufferPage(buffer.computePageSize(MAX_PAGE_SIZE), "direct", true);

        Assert.assertFalse(page.isClosed());
        Assert.assertNotNull(page.getTensor());
        page.close();
        Assert.assertTrue(page.isClosed());
        page.close();
    }

    @Test
    public void lazilyAllocatesKeyValuePagesAndReturnsContextSlices() {
        TestModel model = model(DType.F32, null);
        KvBufferCache cache = new KvBufferCache(model);
        KvBufferCache.KvBuffer buffer = cache.new KvBuffer(UUID.randomUUID(), MAX_PAGE_SIZE, true);

        AbstractTensor keyAtZero = buffer.getKeyTensorForPosition(0, 0);
        AbstractTensor keyAtNextContextPage = buffer.getKeyTensorForPosition(0, 1);
        AbstractTensor keyAtNextLayerPage = buffer.getKeyTensorForPosition(2, 0);
        AbstractTensor valueAtZero = buffer.getValTensorForPosition(0, 0);

        Assert.assertEquals(2, keyAtZero.dims());
        Assert.assertEquals(4, keyAtZero.shape().last());
        put(keyAtZero, 1.0f);
        put(keyAtNextContextPage, 2.0f);
        put(keyAtNextLayerPage, 3.0f);
        put(valueAtZero, 4.0f);

        assertValues(keyAtZero, 1.0f);
        assertValues(keyAtNextContextPage, 2.0f);
        assertValues(keyAtNextLayerPage, 3.0f);
        assertValues(valueAtZero, 4.0f);

        AbstractTensor[] keys = buffer.getKeyTensorsUptoPosition(0, 2);
        AbstractTensor[] values = buffer.getValTensorsUptoPosition(0, 2);
        Assert.assertEquals(3, keys.length);
        Assert.assertEquals(3, values.length);
        assertValues(keys[0], 1.0f);
        assertValues(keys[1], 2.0f);
        assertValues(values[0], 4.0f);

        buffer.close();
        buffer.close();
        assertValues(buffer.getKeyTensorForPosition(0, 0), 0.0f);
        assertValues(buffer.getKeyTensorsUptoPosition(0, 0)[0], 0.0f);
        buffer.close();
        cache.close();
    }

    @Test
    public void usesSparsePageShapeForDistributedKvSegments() {
        Config config = new Config(
            5,
            8,
            8,
            4,
            2,
            3,
            1e-5f,
            100,
            1,
            List.of(2),
            ActivationFunction.Type.SILU,
            10000.0,
            1.0
        );
        config.setDistributedContext(DistributedContext.builder(config).setModelShard(0).setNumModelShards(2).build());
        TestModel model = new TestModel(config, DType.F32);
        KvBufferCache.KvBuffer buffer = new KvBufferCache(model).new KvBuffer(UUID.randomUUID(), MAX_PAGE_SIZE, true);

        KvBufferCache.KvPageContext pageContext = buffer.computePageSize(MAX_PAGE_SIZE);

        Assert.assertTrue(pageContext.pageShape.isSparse());
        Assert.assertEquals(4, pageContext.pageShape.last());
        Assert.assertEquals(2, pageContext.pageShape.sparseColumnLength());
        buffer.close();
    }

    @Test
    public void persistsFloatPagesInWorkingDirectory() throws IOException {
        workingDirectory = Files.createTempDirectory("jlama-kv-cache-");
        TestModel model = model(DType.F32, workingDirectory);
        KvBufferCache cache = new KvBufferCache(model);
        UUID session = UUID.randomUUID();
        KvBufferCache.KvBuffer buffer = cache.new KvBuffer(session, MAX_PAGE_SIZE, false);

        put(buffer.getKeyTensorForPosition(0, 0), 12.5f);
        buffer.close();

        Path pageFile = workingDirectory.resolve(session + "-L0C0.page");
        Assert.assertTrue(Files.exists(pageFile));
        Assert.assertEquals(64, Files.size(pageFile));

        KvBufferCache.KvBuffer reopened = cache.new KvBuffer(session, MAX_PAGE_SIZE, false);
        assertValues(reopened.getKeyTensorForPosition(0, 0), 12.5f);
        reopened.close();
        cache.close();
    }

    @Test
    public void publicSessionCacheReopensPersistedBufferAfterClose() throws IOException {
        workingDirectory = Files.createTempDirectory("jlama-kv-cache-");
        TestModel model = model(DType.F32, workingDirectory);
        KvBufferCache cache = new KvBufferCache(model);
        UUID session = UUID.randomUUID();

        put(cache.getKvBuffer(session).getKeyTensorForPosition(0, 0), 7.5f);
        cache.close();

        KvBufferCache.KvBuffer reopened = cache.getKvBuffer(session);
        assertValues(reopened.getKeyTensorForPosition(0, 0), 7.5f);
        cache.close();
    }

    @Test
    public void persistsBFloat16PagesInWorkingDirectory() throws IOException {
        workingDirectory = Files.createTempDirectory("jlama-kv-cache-");
        TestModel model = model(DType.BF16, workingDirectory);
        KvBufferCache cache = new KvBufferCache(model);
        UUID session = UUID.randomUUID();
        KvBufferCache.KvBuffer buffer = cache.new KvBuffer(session, MAX_PAGE_SIZE, false);

        put(buffer.getValTensorForPosition(0, 0), 12.5f);
        buffer.close();

        KvBufferCache.KvBuffer reopened = cache.new KvBuffer(session, MAX_PAGE_SIZE, false);
        assertValues(reopened.getValTensorForPosition(0, 0), 12.5f, 0.1f);
        reopened.close();
        cache.close();
    }

    @Test
    public void rejectsUnsupportedDiskBackedDType() throws IOException {
        workingDirectory = Files.createTempDirectory("jlama-kv-cache-");
        TestModel model = model(DType.I8, workingDirectory);
        KvBufferCache cache = new KvBufferCache(model);
        KvBufferCache.KvBuffer buffer = cache.new KvBuffer(UUID.randomUUID(), MAX_PAGE_SIZE, false);

        try {
            cache.new KvBufferPage(buffer.computePageSize(MAX_PAGE_SIZE), "unsupported", false);
            Assert.fail("Expected unsupported disk-backed dtype to be rejected");
        } catch (UnsupportedOperationException expected) {
            Assert.assertEquals("Only F32/BF16 is supported for now", expected.getMessage());
        }
    }

    @Test
    public void wrapsDiskPageOpenFailures() throws IOException {
        workingDirectory = Files.createTempDirectory("jlama-kv-cache-");
        TestModel model = model(DType.F32, workingDirectory);
        KvBufferCache cache = new KvBufferCache(model);
        KvBufferCache.KvBuffer buffer = cache.new KvBuffer(UUID.randomUUID(), MAX_PAGE_SIZE, false);
        Files.delete(workingDirectory);

        try {
            cache.new KvBufferPage(buffer.computePageSize(MAX_PAGE_SIZE), "missing-directory", false);
            Assert.fail("Expected a failed page open to be wrapped in IOError");
        } catch (IOError expected) {
            Assert.assertTrue(expected.getCause() instanceof IOException);
        }
    }

    private static TestModel model(DType workingDType, Path workingDirectory) {
        Config config = config(3);
        if (workingDirectory != null) config.setWorkingDirectory(workingDirectory.toFile());
        return new TestModel(config, workingDType);
    }

    private static Config config(int numberOfLayers) {
        return new Config(
            5,
            4,
            8,
            2,
            2,
            numberOfLayers,
            1e-5f,
            100,
            1,
            List.of(2),
            ActivationFunction.Type.SILU,
            10000.0,
            1.0
        );
    }

    private static void put(AbstractTensor tensor, float value) {
        for (int i = 0; i < tensor.shape().last(); i++) tensor.set(value, 0, i);
    }

    private static void assertValues(AbstractTensor tensor, float expected) {
        assertValues(tensor, expected, 0.0f);
    }

    private static void assertValues(AbstractTensor tensor, float expected, float delta) {
        for (int i = 0; i < tensor.shape().last(); i++) Assert.assertEquals(expected, tensor.get(0, i), delta);
    }

    private static void expectIllegalArgument(Runnable action) {
        try {
            action.run();
            Assert.fail("Expected IllegalArgumentException");
        } catch (IllegalArgumentException expected) {}
    }

    private static final class TestModel extends AbstractModel {
        private TestModel(Config config, DType workingDType) {
            super(
                InferenceType.INPUT_TO_EMBEDDING,
                config,
                new TestWeightLoader(),
                null,
                workingDType,
                workingDType,
                Optional.of(workingDType)
            );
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
        public ModelSupport.ModelType getModelType() {
            return null;
        }
    }

    private static final class TestWeightLoader implements WeightLoader {
        @Override
        public Map<String, String> metadata() {
            return Collections.emptyMap();
        }

        @Override
        public Map<String, TensorInfo> tensorInfoMap() {
            return Collections.emptyMap();
        }

        @Override
        public AbstractTensor load(String name, com.github.tjake.jlama.model.DistributedContext dctx, boolean sparseRows, boolean sparseColumns) {
            return null;
        }

        @Override
        public DType getModelDType() {
            return DType.F32;
        }

        @Override
        public void close() {}
    }
}
