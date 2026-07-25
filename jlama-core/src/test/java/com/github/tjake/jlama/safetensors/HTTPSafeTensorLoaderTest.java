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
import com.github.tjake.jlama.util.JsonSupport;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Optional;
import org.junit.Assert;
import org.junit.Test;

public class HTTPSafeTensorLoaderTest {

    @Test
    public void loadsCachedIndexedTensorAndReusesLoadedLayer() throws Exception {
        Path root = Files.createTempDirectory("http-safe-tensor-loader-");
        int headerOffset = writeHeader(root, "shard.safetensors", "weights", Map.of("format", "test"));
        writeData(root, "shard.safetensors", headerOffset, new float[] { 1.25f, -2.5f });
        Files.write(
            root.resolve(SafeTensorIndex.MODEL_INDEX_JSON),
            JsonSupport.om.writeValueAsBytes(
                Map.of(
                    "metadata", Map.of("source", "unit-test"),
                    "weight_map", Map.of("weights", "shard.safetensors")
                )
            )
        );

        HTTPSafeTensorLoader loader = new HTTPSafeTensorLoader(
            root,
            "owner",
            "model",
            DType.F32,
            Optional.of("main"),
            Optional.of("token")
        );
        try {
            Assert.assertEquals(Map.of("source", "unit-test"), loader.metadata());
            Assert.assertEquals(DType.F32, loader.getModelDType());
            Assert.assertTrue(loader.tensorInfoMap().isEmpty());

            AbstractTensor tensor = loader.load("weights");
            Assert.assertEquals(2, tensor.dims());
            Assert.assertEquals(2, tensor.shape().size());
            Assert.assertEquals(1.25f, tensor.get(0, 0), 0.0001f);
            Assert.assertEquals(-2.5f, tensor.get(0, 1), 0.0001f);
            Assert.assertTrue(loader.isWeightPresent("weights"));
            Assert.assertSame(tensor, loader.load("weights"));
            Assert.assertEquals(DType.F32, loader.tensorInfoMap().get("weights").dType);
        } finally {
            loader.close();
        }

        Assert.assertTrue(loader.tensorInfoMap().isEmpty());
    }

    @Test
    public void usesSingleModelFallbackWhenIndexIsMissing() throws Exception {
        Path root = Files.createTempDirectory("http-safe-tensor-loader-single-");
        int headerOffset = writeHeader(root, SafeTensorIndex.SINGLE_MODEL_NAME, "layer", Map.of());
        writeData(root, SafeTensorIndex.SINGLE_MODEL_NAME, headerOffset, new float[] { 3.0f, 4.0f });

        try (HTTPSafeTensorLoader loader = new HTTPSafeTensorLoader(
                root,
                "owner",
                "model",
                DType.F32,
                Optional.empty(),
                Optional.empty()
        )) {
            AbstractTensor tensor = loader.load("layer");
            Assert.assertEquals(3.0f, tensor.get(0, 0), 0.0001f);
            Assert.assertEquals(4.0f, tensor.get(0, 1), 0.0001f);
            Assert.assertTrue(loader.metadata().isEmpty());
        }
    }

    @Test
    public void rejectsInvalidLoadRequests() throws Exception {
        Path root = Files.createTempDirectory("http-safe-tensor-loader-validation-");
        int headerOffset = writeHeader(root, SafeTensorIndex.SINGLE_MODEL_NAME, "layer", Map.of());
        writeData(root, SafeTensorIndex.SINGLE_MODEL_NAME, headerOffset, new float[] { 3.0f, 4.0f });
        Files.write(
            root.resolve(SafeTensorIndex.MODEL_INDEX_JSON),
            JsonSupport.om.writeValueAsBytes(
                Map.of("metadata", Map.of(), "weight_map", Map.of("layer", SafeTensorIndex.SINGLE_MODEL_NAME, "other", "other.safetensors"))
            )
        );

        try (HTTPSafeTensorLoader loader = new HTTPSafeTensorLoader(
                root,
                "owner",
                "model",
                DType.F32,
                Optional.empty(),
                Optional.empty()
        )) {
            try {
                loader.load("layer", null, true, true);
                Assert.fail("Expected sparse row and column validation to fail");
            } catch (IllegalArgumentException expected) {
                Assert.assertEquals("Cannot have both sparse rows and columns", expected.getMessage());
            }

            try {
                loader.load("missing");
                Assert.fail("Expected an unknown weight to be rejected");
            } catch (IllegalArgumentException expected) {
                Assert.assertEquals("Unknown weight: missing", expected.getMessage());
            }
        }
    }

    private static int writeHeader(Path root, String weightFile, String tensorName, Map<String, String> metadata) throws Exception {
        Map<String, Object> tensor = new LinkedHashMap<>();
        tensor.put("dtype", "F32");
        tensor.put("shape", new int[] { 2 });
        tensor.put("data_offsets", new long[] { 0, 8 });

        Map<String, Object> header = new LinkedHashMap<>();
        header.put(tensorName, tensor);
        if (!metadata.isEmpty()) header.put("__metadata__", metadata);

        byte[] json = JsonSupport.om.writeValueAsBytes(header);
        ByteBuffer bytes = ByteBuffer.allocate(Long.BYTES + json.length).order(ByteOrder.LITTLE_ENDIAN);
        bytes.putLong(json.length).put(json);
        Files.write(root.resolve(weightFile + ".header"), bytes.array());
        return Long.BYTES + json.length;
    }

    private static void writeData(Path root, String weightFile, int headerOffset, float[] values) throws Exception {
        int dataLength = values.length * Float.BYTES;
        ByteBuffer bytes = ByteBuffer.allocate(dataLength).order(ByteOrder.LITTLE_ENDIAN);
        for (float value : values) bytes.putFloat(value);
        Files.write(root.resolve(weightFile + ".part." + headerOffset + "_" + (headerOffset + dataLength)), bytes.array());
    }
}
