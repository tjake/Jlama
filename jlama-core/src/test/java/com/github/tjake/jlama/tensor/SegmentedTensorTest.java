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

import com.github.tjake.jlama.safetensors.DType;
import com.github.tjake.jlama.safetensors.TensorInfo;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.channels.FileChannel;
import java.nio.file.StandardOpenOption;
import java.util.List;
import jdk.incubator.vector.ShortVector;
import org.junit.Assert;
import org.junit.Test;

public class SegmentedTensorTest {

    @Test
    public void rejectsInvalidSegmentLists() {
        try (BFloat16BufferTensor valid = tensor(1, 2, 2)) {
            expectIllegalArgument(() -> SegmentedTensor.wrap(List.of(valid)));
            expectIllegalArgument(() -> SegmentedTensor.wrap(List.of(new BFloat16BufferTensor(TensorShape.of(1, 2, 2)), valid)));
            expectIllegalArgument(() -> SegmentedTensor.wrap(List.of(valid, new BFloat16BufferTensor(1))));
            expectIllegalArgument(() -> SegmentedTensor.wrap(List.of(valid, new BFloat16BufferTensor(1, 3))));
        }
    }

    @Test
    public void savesAllSegmentsAsOneTensor() throws IOException {
        try (SegmentedTensor segmented = SegmentedTensor.wrap(List.of(tensor(1, 2, 1), tensor(3, 4, 1)))) {
            Path path = Files.createTempFile("segmented-tensor-", ".bin");
            try {
                TensorInfo info;
                try (FileChannel channel = FileChannel.open(path, StandardOpenOption.WRITE)) {
                    info = segmented.save(channel);
                }

                Assert.assertEquals(DType.BF16, info.dType);
                Assert.assertArrayEquals(new int[]{2, 2}, info.shape);
                Assert.assertArrayEquals(new long[]{0, 8}, info.dataOffsets);
                Assert.assertEquals(8L, Files.size(path));
            } finally {
                Files.deleteIfExists(path);
            }
        }
    }

    @Test
    public void reportsUnsupportedDenseOperations() {
        try (SegmentedTensor segmented = SegmentedTensor.wrap(List.of(tensor(1, 2, 2), tensor(3, 4, 1)))) {
            ShortVector vector = ShortVector.zero(ShortVector.SPECIES_PREFERRED);

            expectUnsupported(() -> segmented.get(0, 0));
            expectUnsupported(() -> segmented.set(1.0f, 0, 0));
            expectUnsupported(() -> segmented.getVector(ShortVector.SPECIES_PREFERRED, 0, 0));
            expectUnsupported(() -> segmented.intoTensor(vector, 0, 0));
            expectUnsupported(segmented::getMemorySegment);
            expectUnsupported(() -> segmented.getMemorySegmentOffset(0));
            expectUnsupported(() -> segmented.copyFrom(segmented, 0, 0, 1));
            expectUnsupported(segmented::clear);
            expectUnsupported(() -> segmented.make(TensorShape.of(2, 2)));
            expectUnsupported(() -> segmented.make(0, 1, TensorShape.of(1, 1), false));

            Assert.assertTrue(segmented.toString().contains("SegmentedBF16Tensor"));
            Assert.assertTrue(segmented.toString().contains("tensors=2"));
        }
    }

    private static BFloat16BufferTensor tensor(float first, float second, int rows) {
        BFloat16BufferTensor tensor = new BFloat16BufferTensor(rows, 2);
        for (int row = 0; row < rows; row++) {
            tensor.set(first + row * 2, row, 0);
            tensor.set(second + row * 2, row, 1);
        }
        return tensor;
    }

    private static void expectIllegalArgument(Runnable action) {
        try {
            action.run();
            Assert.fail("Expected IllegalArgumentException");
        } catch (IllegalArgumentException expected) {}
    }

    private static void expectUnsupported(Runnable action) {
        try {
            action.run();
            Assert.fail("Expected UnsupportedOperationException");
        } catch (UnsupportedOperationException expected) {}
    }
}
