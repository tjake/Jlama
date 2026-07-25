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
import java.util.Arrays;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorMask;
import org.junit.Assert;
import org.junit.Test;

public class AbstractTensorTest {

    @Test
    public void exposesShapeMetadataAndUid() {
        try (FloatBufferTensor tensor = new FloatBufferTensor(2, 3)) {

            Assert.assertEquals(2, tensor.dims());
            Assert.assertArrayEquals(new int[]{2, 3}, new int[]{tensor.shape().dim(0), tensor.shape().dim(1)});
            Assert.assertEquals(6L, tensor.size());
            Assert.assertEquals(DType.F32, tensor.dType());
            Assert.assertEquals(3, tensor.getStride());
            Assert.assertEquals(5, tensor.getOffset(1, 2));

            String originalUid = tensor.getUid();
            Assert.assertNotNull(originalUid);
            Assert.assertFalse(originalUid.isEmpty());
            tensor.setUid("test-uid");
            Assert.assertEquals("test-uid", tensor.getUid());
        }
    }

    @Test
    public void slicesAndCachesRows() {
        FloatBufferTensor tensor = matrix(1, 2, 3, 4, 5, 6);

        AbstractTensor firstRow = tensor.slice(true, 0);
        AbstractTensor cachedFirstRow = tensor.slice(true, 0);

        Assert.assertSame(firstRow, cachedFirstRow);
        Assert.assertArrayEquals(new int[] { 1, 3 }, new int[] { firstRow.shape().dim(0), firstRow.shape().dim(1) });
        assertValues(firstRow, new float[] { 1, 2, 3 });

        AbstractTensor secondRow = tensor.slice(1);
        assertValues(secondRow, new float[] { 4, 5, 6 });
    }

    @Test
    public void copiesShapeAndReleasesCachedTensor() {
        FloatBufferTensor tensor = new FloatBufferTensor(2, 3);
        AbstractTensor copy = tensor.copyShape();

        Assert.assertNotSame(tensor, copy);
        Assert.assertEquals(tensor.shape(), copy.shape());
        Assert.assertEquals(tensor.dType(), copy.dType());

        copy.set(9.0f, 0, 0);
        copy.close();
        AbstractTensor reused = tensor.copyShape();
        Assert.assertSame(copy, reused);
        Assert.assertEquals(0.0f, reused.get(0, 0), 0.0f);
        reused.close();
    }

    @Test
    public void sparsifiesColumnsAndPreservesAlreadyDenseRanges() {
        FloatBufferTensor tensor = rectangle(4, 1, 2, 3, 4, 5, 6, 7, 8);

        AbstractTensor sparse = tensor.sparsify(1, 2);
        Assert.assertTrue(sparse.shape().isSparse());
        Assert.assertEquals(1, sparse.shape().sparseColumnOffset());
        Assert.assertEquals(2, sparse.shape().sparseColumnLength());
        Assert.assertEquals(4L, sparse.size());
        Assert.assertEquals(2.0f, sparse.get(0, 1), 0.0f);
        Assert.assertEquals(3.0f, sparse.get(0, 2), 0.0f);
        Assert.assertEquals(6.0f, sparse.get(1, 1), 0.0f);
        Assert.assertEquals(7.0f, sparse.get(1, 2), 0.0f);

        Assert.assertSame(tensor, tensor.sparsify(0, tensor.shape().last()));
        Assert.assertSame(sparse, sparse.sparsify(0, 1));
    }

    @Test
    public void splitsTensorIntoEqualChunks() {
        try (FloatBufferTensor tensor = rectangle(4, 1, 2, 3, 4, 5, 6, 7, 8)) {

            AbstractTensor[] chunks = tensor.split(2, 1);

            Assert.assertEquals(2, chunks.length);
            Assert.assertArrayEquals(new int[]{2, 2}, new int[]{chunks[0].shape().dim(0), chunks[0].shape().dim(1)});
            assertValues(chunks[0], new float[]{1, 2, 3, 4});
            assertValues(chunks[1], new float[]{5, 6, 7, 8});

            try {
                tensor.split(3, 1);
                Assert.fail("Expected unequal chunks to be rejected");
            } catch (IllegalStateException expected) {
            }
        }
    }

    @Test
    public void iteratesFromInnermostDimensionAndResetsCursor() {
        FloatBufferTensor tensor = new FloatBufferTensor(2, 3);
        int[] cursor = { 0, 0 };
        int[][] expected = { { 0, 1 }, { 0, 2 }, { 1, 0 }, { 1, 1 }, { 1, 2 } };

        for (int[] position : expected) {
            Assert.assertTrue(tensor.iterate(cursor));
            Assert.assertArrayEquals(position, cursor);
        }
        Assert.assertFalse(tensor.iterate(cursor));
        Assert.assertArrayEquals(new int[] { 0, 0 }, cursor);
    }

    @Test
    public void transposesValuesAcrossAllDimensions() {
        FloatBufferTensor tensor = matrix(1, 2, 3, 4, 5, 6);

        AbstractTensor transposed = tensor.transpose();

        Assert.assertArrayEquals(new int[] { 3, 2 }, new int[] { transposed.shape().dim(0), transposed.shape().dim(1) });
        assertValues(transposed, new float[] { 1, 4, 2, 5, 3, 6 });
    }

    @Test
    public void copiesAndClearsTensorStorage() {
        FloatBufferTensor source = matrix(1, 2, 3, 4, 5, 6);
        FloatBufferTensor destination = new FloatBufferTensor(2, 3);

        destination.copyFrom(source, 0, 0, 6);
        assertValues(destination, new float[] { 1, 2, 3, 4, 5, 6 });
        destination.clear();
        assertValues(destination, new float[] { 0, 0, 0, 0, 0, 0 });
    }

    @Test
    public void makesSupportedTensorTypes() {
        AbstractTensor f32 = AbstractTensor.make(DType.F32, TensorShape.of(2, 3));
        AbstractTensor bf16 = AbstractTensor.make(DType.BF16, TensorShape.of(2, 3));
        AbstractTensor i8 = AbstractTensor.make(DType.I8, TensorShape.of(32));

        Assert.assertEquals(DType.F32, f32.dType());
        Assert.assertEquals(DType.BF16, bf16.dType());
        Assert.assertEquals(DType.I8, i8.dType());
        Assert.assertEquals(32L, i8.size());
    }

    @Test
    public void quantizesDenseAndLeavesUnsupportedCasesAlone() {
        FloatBufferTensor vector = new FloatBufferTensor(4);
        Assert.assertSame(vector, vector.quantize(DType.BF16));

        FloatBufferTensor source = new FloatBufferTensor(2, 32);
        fill(source);
        AbstractTensor bf16 = source.quantize(DType.BF16, true);
        Assert.assertEquals(DType.BF16, bf16.dType());
        Assert.assertEquals(source.size(), bf16.size());
        Assert.assertEquals(source.get(0, 0), bf16.get(0, 0), 0.01f);

        Assert.assertSame(source, source.quantize(DType.F32));
        AbstractTensor sparse = source.sparsify(0, 16);
        Assert.assertSame(sparse, sparse.quantize(DType.BF16, true));
    }

    @Test
    public void savesDenseTensorAndRejectsSparseTensor() throws IOException {
        try (FloatBufferTensor tensor = matrix(1, 2, 3, 4, 5, 6)) {
            Path path = Files.createTempFile("abstract-tensor-", ".bin");
            try {
                TensorInfo info;
                try (FileChannel channel = FileChannel.open(path, StandardOpenOption.WRITE)) {
                    info = tensor.save(channel);
                }

                Assert.assertEquals(DType.F32, info.dType);
                Assert.assertArrayEquals(new int[]{2, 3}, info.shape);
                Assert.assertArrayEquals(new long[]{0, 24}, info.dataOffsets);
                Assert.assertEquals(24L, Files.size(path));

                try (FileChannel channel = FileChannel.open(path, StandardOpenOption.WRITE)) {
                    tensor.sparsify(1, 1).save(channel);
                    Assert.fail("Expected sparse tensors to be rejected");
                } catch (IllegalArgumentException expected) {
                }
            } finally {
                Files.deleteIfExists(path);
            }
        }
    }

    @Test(expected = UnsupportedOperationException.class)
    public void maskedVectorWritesAreUnsupportedByDefault() {
        FloatVector vector = FloatVector.zero(FloatVector.SPECIES_PREFERRED);
        VectorMask<Float> mask = VectorMask.fromLong(FloatVector.SPECIES_PREFERRED, -1L);
        new FloatBufferTensor(2, 3).intoTensor(vector, mask, 0, 0);
    }

    @Test
    public void debugPrintsVectorContents() {
        new FloatBufferTensor(3).debug("tensor");
    }

    private static FloatBufferTensor matrix(float... values) {
        return rectangle(3, values);
    }

    private static FloatBufferTensor rectangle(int columns, float... values) {
        Assert.assertEquals(0, values.length % columns);
        FloatBufferTensor tensor = new FloatBufferTensor(values.length / columns, columns);
        for (int i = 0; i < values.length; i++) tensor.set(values[i], i / columns, i % columns);
        return tensor;
    }

    private static void fill(FloatBufferTensor tensor) {
        int value = 1;
        for (int row = 0; row < tensor.shape().dim(0); row++) {
            for (int column = 0; column < tensor.shape().dim(1); column++) tensor.set(value++, row, column);
        }
    }

    private static void assertValues(AbstractTensor tensor, float[] expected) {
        float[] actual = new float[(int) tensor.size()];
        int index = 0;
        int[] cursor = new int[tensor.dims()];
        do {
            actual[index++] = tensor.get(cursor);
        } while (index < actual.length && tensor.iterate(cursor));
        Assert.assertArrayEquals(Arrays.toString(expected), expected, actual, 0.0f);
    }
}
