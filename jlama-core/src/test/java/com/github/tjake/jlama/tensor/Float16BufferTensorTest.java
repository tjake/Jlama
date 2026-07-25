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
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.ShortBuffer;
import jdk.incubator.vector.ShortVector;
import org.junit.Assert;
import org.junit.Test;

public class Float16BufferTensorTest {

    @Test
    public void storesAndReadsHalfPrecisionValues() {
        try (Float16BufferTensor tensor = new Float16BufferTensor(2, 3)) {

            tensor.set(1.5f, 0, 0);
            tensor.set(-2.25f, 0, 1);
            tensor.set(0.3333f, 0, 2);
            tensor.set(65504.0f, 1, 0);
            tensor.set(Float.POSITIVE_INFINITY, 1, 1);
            tensor.set(Float.NaN, 1, 2);

            Assert.assertEquals(DType.F16, tensor.dType());
            Assert.assertEquals(6L, tensor.size());
            Assert.assertEquals(1.5f, tensor.get(0, 0), 0.0f);
            Assert.assertEquals(-2.25f, tensor.get(0, 1), 0.0f);
            Assert.assertEquals(0.3333f, tensor.get(0, 2), 0.001f);
            Assert.assertEquals(65504.0f, tensor.get(1, 0), 0.0f);
            Assert.assertEquals(Float.POSITIVE_INFINITY, tensor.get(1, 1), 0.0f);
            Assert.assertTrue(Float.isNaN(tensor.get(1, 2)));
            Assert.assertEquals(4, tensor.getMemorySegmentOffset(2));
            Assert.assertEquals(12L, tensor.getMemorySegment().byteSize());
        }
    }

    @Test
    public void convertsValuesFromAnotherTensor() {
        FloatBufferTensor source = new FloatBufferTensor(2, 2);
        source.set(1.25f, 0, 0);
        source.set(-3.75f, 0, 1);
        source.set(0.1f, 1, 0);
        source.set(12.5f, 1, 1);

        Float16BufferTensor converted = new Float16BufferTensor(source);

        Assert.assertEquals(1.25f, converted.get(0, 0), 0.0f);
        Assert.assertEquals(-3.75f, converted.get(0, 1), 0.0f);
        Assert.assertEquals(0.1f, converted.get(1, 0), 0.001f);
        Assert.assertEquals(12.5f, converted.get(1, 1), 0.0f);

        try {
            new Float16BufferTensor(converted);
            Assert.fail("Expected conversion from F16 to F16 to be rejected");
        } catch (IllegalArgumentException expected) {}
    }

    @Test
    public void slicesRowsAndCachesTheSlice() {
        AbstractTensor sparse;
        try (Float16BufferTensor tensor = new Float16BufferTensor(2, 3)) {
            for (int row = 0; row < 2; row++) {
                for (int column = 0; column < 3; column++) tensor.set(row * 3 + column + 1, row, column);
            }

            AbstractTensor first = tensor.slice(true, 0);
            AbstractTensor cachedFirst = tensor.slice(true, 0);
            AbstractTensor second = tensor.slice(1);

            Assert.assertSame(first, cachedFirst);
            Assert.assertArrayEquals(new int[]{1, 3}, new int[]{first.shape().dim(0), first.shape().dim(1)});
            assertValues(first, new float[]{1, 2, 3});
            assertValues(second, new float[]{4, 5, 6});

            sparse = tensor.sparsify(1, 2);
        }
        Assert.assertTrue(sparse.shape().isSparse());
        Assert.assertEquals(DType.F16, sparse.dType());
        Assert.assertEquals(2.0f, sparse.get(0, 1), 0.0f);
        Assert.assertEquals(5.0f, sparse.get(1, 1), 0.0f);
    }

    @Test
    public void acceptsDirectShortBuffersOnly() {
        ShortBuffer direct = ByteBuffer.allocateDirect(4).order(ByteOrder.nativeOrder()).asShortBuffer();
        direct.put(0, Float.floatToFloat16(2.5f));
        direct.put(1, Float.floatToFloat16(-0.5f));

        try (Float16BufferTensor tensor = new Float16BufferTensor("direct", direct, TensorShape.of(2), false)) {

            Assert.assertEquals(2.5f, tensor.get(0, 0), 0.0f);
            Assert.assertEquals(-0.5f, tensor.get(0, 1), 0.0f);
        }

        try {
            try (Float16BufferTensor float16BufferTensor = new Float16BufferTensor(ShortBuffer.allocate(2), TensorShape.of(2), false)) {
            }
            Assert.fail("Expected heap-backed buffers to be rejected");
        } catch (IllegalArgumentException expected) {}
    }

    @Test
    public void loadsAndStoresPreferredShortVectors() {
        ShortVector speciesZero = ShortVector.zero(ShortVector.SPECIES_PREFERRED);
        ShortVector vector;
        try (Float16BufferTensor source = new Float16BufferTensor(ShortVector.SPECIES_PREFERRED.length())) {
            for (int i = 0; i < source.shape().last(); i++) source.set(i + 0.5f, 0, i);

            vector = source.getVector(ShortVector.SPECIES_PREFERRED, 0, 0);
        }
        try (Float16BufferTensor destination = new Float16BufferTensor(ShortVector.SPECIES_PREFERRED.length())) {
            destination.intoTensor(vector, 0, 0);

            Assert.assertEquals(speciesZero.length(), vector.length());
            for (int i = 0; i < destination.shape().last(); i++)
                Assert.assertEquals(i + 0.5f, destination.get(0, i), 0.0f);
        }
    }

    @Test
    public void describesItsContents() {
        try (Float16BufferTensor tensor = new Float16BufferTensor(2)) {
            tensor.set(1.0f, 0, 0);
            tensor.set(-2.0f, 0, 1);

            Assert.assertTrue(tensor.toString().contains("Float16BufferTensor"));
            Assert.assertTrue(tensor.toString().contains("shape="));
        }
    }

    private static void assertValues(AbstractTensor tensor, float[] expected) {
        int[] cursor = new int[tensor.dims()];
        float[] actual = new float[(int) tensor.size()];
        int index = 0;
        do {
            actual[index++] = tensor.get(cursor);
        } while (index < actual.length && tensor.iterate(cursor));
        Assert.assertArrayEquals(expected, actual, 0.0f);
    }
}
