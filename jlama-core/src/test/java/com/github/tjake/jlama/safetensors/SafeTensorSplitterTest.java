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

import com.fasterxml.jackson.databind.JsonNode;
import com.github.tjake.jlama.tensor.AbstractTensor;
import com.github.tjake.jlama.util.JsonSupport;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.Assert;
import org.junit.Test;

public class SafeTensorSplitterTest {

    @Test
    public void calculatesChunkNamesFromTensorAndFileOffsets() {
        TensorInfo firstChunk = new TensorInfo(DType.F32, new long[] { 1, 2 }, new long[] { 0, 10 });
        TensorInfo secondChunk = new TensorInfo(
            DType.F32,
            new long[] { 1, 2 },
            new long[] { SafeTensorSplitter.MAX_CHUNK_SIZE, SafeTensorSplitter.MAX_CHUNK_SIZE + 10 }
        );

        Assert.assertEquals("model-00000-of-00000.safetensor", SafeTensorSplitter.getChunkFile(firstChunk, 100));
        Assert.assertEquals(
            "model-00001-of-00002.safetensor",
            SafeTensorSplitter.getChunkFile(secondChunk, SafeTensorSplitter.MAX_CHUNK_SIZE * 2 + 100)
        );
    }

    @Test
    public void splitsSingleModelAndWritesLoadableIndexedChunks() throws Exception {
        Path root = Files.createTempDirectory("safe-tensor-splitter-");
        writeSingleModel(root, "weights", new float[] { 1.5f, -2.0f });

        SafeTensorSplitter.main(new String[] { root.toString() });

        Path indexPath = root.resolve(SafeTensorIndex.MODEL_INDEX_JSON);
        Assert.assertTrue(Files.exists(indexPath));
        JsonNode index = JsonSupport.om.readTree(indexPath.toFile());
        String chunkName = index.get("weight_map").get("weights").asText();
        Assert.assertEquals("model-00000-of-00000.safetensor", chunkName);
        Assert.assertTrue(Files.exists(root.resolve(chunkName)));

        try (WeightLoader loader = SafeTensorSupport.loadWeights(root.toFile())) {
            Assert.assertEquals(List.of("weights"), List.copyOf(loader.tensorInfoMap().keySet()));
            AbstractTensor tensor = loader.load("weights");
            Assert.assertEquals(1.5f, tensor.get(0, 0), 0.0001f);
            Assert.assertEquals(-2.0f, tensor.get(0, 1), 0.0001f);
        }
    }

    @Test
    public void validatesCommandArgumentsAndModelState() throws Exception {
        try {
            SafeTensorSplitter.main(new String[0]);
            Assert.fail("Expected a missing model name to be rejected");
        } catch (IllegalArgumentException expected) {
            Assert.assertEquals("Missing model name", expected.getMessage());
        }

        Path file = Files.createTempFile("safe-tensor-splitter-file-", ".tmp");
        try {
            SafeTensorSplitter.main(new String[] { file.toString() });
            Assert.fail("Expected a non-directory model path to be rejected");
        } catch (IllegalArgumentException expected) {
            Assert.assertEquals("Not a directory", expected.getMessage());
        }

        Path alreadySplit = Files.createTempDirectory("safe-tensor-splitter-index-");
        Files.write(alreadySplit.resolve(SafeTensorIndex.MODEL_INDEX_JSON), new byte[] { '{', '}' });
        try {
            SafeTensorSplitter.main(new String[] { alreadySplit.toString() });
            Assert.fail("Expected an already split model to be rejected");
        } catch (IllegalArgumentException expected) {
            Assert.assertEquals("Already split", expected.getMessage());
        }

        Path missingModel = Files.createTempDirectory("safe-tensor-splitter-missing-");
        try {
            SafeTensorSplitter.main(new String[] { missingModel.toString() });
            Assert.fail("Expected a missing model file to be rejected");
        } catch (IllegalArgumentException expected) {
            Assert.assertEquals("Missing model file", expected.getMessage());
        }
    }

    private static void writeSingleModel(Path root, String tensorName, float[] values) throws Exception {
        Map<String, Object> tensor = new LinkedHashMap<>();
        tensor.put("dtype", "F32");
        tensor.put("shape", new long[] { 1, values.length });
        tensor.put("data_offsets", new long[] { 0, (long) values.length * Float.BYTES });

        Map<String, Object> header = new LinkedHashMap<>();
        header.put(tensorName, tensor);
        byte[] json = JsonSupport.om.writeValueAsBytes(header);

        ByteBuffer output = ByteBuffer.allocate(Long.BYTES + json.length + values.length * Float.BYTES)
            .order(ByteOrder.LITTLE_ENDIAN);
        output.putLong(json.length).put(json);
        for (float value : values) output.putFloat(value);
        Files.write(root.resolve(SafeTensorIndex.SINGLE_MODEL_NAME), output.array());
    }
}
