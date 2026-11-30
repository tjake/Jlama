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
package com.github.tjake.jlama.safetensors;

import com.github.tjake.jlama.tensor.AbstractTensor;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.Assert;
import org.junit.Test;

public class SafeTensorIndexPathTest {

    @Test
    public void loadWithWeightsReadsInPackageShard() throws Exception {
        Path tmp = Files.createTempDirectory("jlama-weight-map-ok");
        Path modelRoot = tmp.resolve("models").resolve("pkg");
        Files.createDirectories(modelRoot);
        writeShard(modelRoot.resolve("local.safetensors"), 0.25f);
        writeIndex(modelRoot, "local.safetensors");

        try (SafeTensorIndex index = SafeTensorIndex.loadWithWeights(modelRoot)) {
            AbstractTensor t = index.load("probe.weight");
            Assert.assertEquals(0.25, t.get(0, 0), 0.0001);
        }
    }

    @Test
    public void loadWithWeightsAllowsShardInSubdirectory() throws Exception {
        Path tmp = Files.createTempDirectory("jlama-weight-map-sub");
        Path modelRoot = tmp.resolve("models").resolve("pkg");
        Path shards = modelRoot.resolve("shards");
        Files.createDirectories(shards);
        writeShard(shards.resolve("local.safetensors"), 0.5f);
        writeIndex(modelRoot, "shards/local.safetensors");

        try (SafeTensorIndex index = SafeTensorIndex.loadWithWeights(modelRoot)) {
            AbstractTensor t = index.load("probe.weight");
            Assert.assertEquals(0.5, t.get(0, 0), 0.0001);
        }
    }

    @Test
    public void loadWithWeightsRejectsRelativePathOutsideModelDirectory() throws Exception {
        Path tmp = Files.createTempDirectory("jlama-weight-map-rel");
        Path modelRoot = tmp.resolve("models").resolve("pkg");
        Path victim = tmp.resolve("victim");
        Files.createDirectories(modelRoot);
        Files.createDirectories(victim);
        writeShard(modelRoot.resolve("local.safetensors"), 0.25f);
        writeShard(victim.resolve("external.safetensors"), 0.625f);
        writeIndex(modelRoot, "../../victim/external.safetensors");

        assertEscapes(modelRoot, "../../victim/external.safetensors");
    }

    @Test
    public void loadWithWeightsRejectsAbsolutePathOutsideModelDirectory() throws Exception {
        Path tmp = Files.createTempDirectory("jlama-weight-map-abs");
        Path modelRoot = tmp.resolve("models").resolve("pkg");
        Path victim = tmp.resolve("victim");
        Files.createDirectories(modelRoot);
        Files.createDirectories(victim);
        Path external = victim.resolve("external.safetensors");
        writeShard(modelRoot.resolve("local.safetensors"), 0.25f);
        writeShard(external, 0.625f);
        writeIndex(modelRoot, external.toAbsolutePath().toString());

        assertEscapes(modelRoot, external.toAbsolutePath().toString());
    }

    @Test
    public void loadSingleFileRejectsPathOutsideModelDirectory() {
        Path tmp;
        try {
            tmp = Files.createTempDirectory("jlama-weight-map-single");
            Path modelRoot = tmp.resolve("models").resolve("pkg");
            Files.createDirectories(modelRoot);
            SafeTensorIndex.loadSingleFile(modelRoot, "../outside.safetensors");
            Assert.fail("expected load to fail");
        } catch (RuntimeException e) {
            Assert.assertTrue(e.getCause() instanceof IOException);
            Assert.assertTrue(e.getCause().getMessage().contains("escapes the model directory"));
        } catch (IOException e) {
            throw new AssertionError(e);
        }
    }

    private static void assertEscapes(Path modelRoot, String weightPath) {
        try {
            SafeTensorIndex.loadWithWeights(modelRoot);
            Assert.fail("expected load to reject " + weightPath);
        } catch (RuntimeException e) {
            Assert.assertTrue(e.getCause() instanceof IOException);
            Assert.assertTrue(e.getCause().getMessage().contains("escapes the model directory"));
            Assert.assertTrue(e.getCause().getMessage().contains(weightPath));
        }
    }

    private static void writeIndex(Path modelRoot, String shard) throws IOException {
        String json = "{\"metadata\":{},\"weight_map\":{\"probe.weight\":\"" + shard.replace("\\", "\\\\") + "\"}}";
        Files.writeString(modelRoot.resolve(SafeTensorIndex.MODEL_INDEX_JSON), json, StandardCharsets.UTF_8);
    }

    /**
     * Minimal one-element F32 safetensors shard named {@code probe.weight}.
     */
    private static void writeShard(Path file, float value) throws IOException {
        String header = "{\"probe.weight\":{\"dtype\":\"F32\",\"shape\":[1,1],\"data_offsets\":[0,4]}}";
        byte[] headerBytes = header.getBytes(StandardCharsets.UTF_8);
        ByteBuffer buf = ByteBuffer.allocate(8 + headerBytes.length + 4).order(ByteOrder.LITTLE_ENDIAN);
        buf.putLong(headerBytes.length);
        buf.put(headerBytes);
        buf.putFloat(value);
        Files.write(file, buf.array());
    }
}
