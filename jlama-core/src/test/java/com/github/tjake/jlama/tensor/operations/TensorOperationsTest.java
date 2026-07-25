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
package com.github.tjake.jlama.tensor.operations;

import com.github.tjake.jlama.safetensors.DType;
import com.github.tjake.jlama.tensor.AbstractTensor;
import com.github.tjake.jlama.tensor.BFloat16BufferTensor;
import com.github.tjake.jlama.tensor.FloatBufferTensor;
import com.github.tjake.jlama.util.MachineSpec;
import java.util.Arrays;
import jdk.incubator.vector.FloatVector;
import org.junit.Assert;
import org.junit.Test;

public class TensorOperationsTest {

    @Test
    public void naiveOperationsHandleElementwiseAndMatrixOperations() {
        NaiveTensorOperations operations = new NaiveTensorOperations();

        Assert.assertEquals("Naive Java Operations", operations.name());
        Assert.assertEquals(Integer.MAX_VALUE, operations.parallelSplitSize());

        FloatBufferTensor a = matrix(new float[][] { { 1, 2, 3 }, { 4, 5, 6 } });
        FloatBufferTensor b = matrix(new float[][] { { 10, 20, 30 }, { 2, 3, 4 } });
        operations.accumulate(a, b, 1, 2);
        assertMatrix(a, new float[][] { { 1, 22, 33 }, { 4, 8, 10 } });

        FloatBufferTensor product = matrix(new float[][] { { 2, 3, 4 }, { 5, 6, 7 } });
        operations.maccumulate(product, b, 0, 3);
        assertMatrix(product, new float[][] { { 20, 60, 120 }, { 10, 18, 28 } });

        FloatBufferTensor vector = vector(1, 2, 3, 4);
        FloatBufferTensor other = vector(5, 6, 7, 8);
        Assert.assertEquals(56.0f, operations.dotProduct(vector, other, 1, 0, 3), 0.0f);

        FloatBufferTensor result = new FloatBufferTensor(2, 2);
        operations.batchDotProduct(
            result,
            matrix(new float[][] { { 1, 2, 3 }, { 4, 5, 6 } }),
            matrix(new float[][] { { 1, 0, 1 }, { 0, 1, 1 } }),
            0,
            0,
            3
        );
        assertMatrix(result, new float[][] { { 4, 5 }, { 10, 11 } });
    }

    @Test
    public void naiveOperationsHandleSaxpyScalingAndQuantization() {
        NaiveTensorOperations operations = new NaiveTensorOperations();

        FloatBufferTensor x = vector(1, 2, 3, 4);
        FloatBufferTensor y = vector(10, 20, 30, 40);
        operations.saxpy(2.0f, x, y, 1, 0, 3);
        assertVector(y, 14, 26, 38, 40);

        operations.scale(0.5f, y, 1, 2);
        assertVector(y, 14, 13, 19, 40);

        FloatBufferTensor alpha = vector(2, 3);
        FloatBufferTensor batchedX = matrix(new float[][] { { 1, 2 }, { 3, 4 } });
        FloatBufferTensor batchedY = vector(10, 20);
        operations.saxpy(alpha, batchedX, batchedY, 0, 0, 2, 0, 0, 2);
        assertVector(batchedY, 21, 36);

        FloatBufferTensor source = new FloatBufferTensor(2, 32);
        fill(source, 1.0f);
        AbstractTensor quantized = operations.quantize(source, DType.BF16, 0, 32);
        Assert.assertEquals(DType.BF16, quantized.dType());
        Assert.assertEquals(1.0f, quantized.get(0, 0), 0.01f);
    }

    @Test
    public void panamaF32OperationsMatchScalarResults() {
        PanamaTensorOperations operations = new PanamaTensorOperations(MachineSpec.VECTOR_TYPE);
        int length = f32Length();

        Assert.assertEquals("Panama Vector Operations", operations.name());
        Assert.assertTrue(operations.parallelSplitSize() > 0);

        FloatBufferTensor a = constantMatrix(3, length, 1.0f);
        FloatBufferTensor b = constantMatrix(4, length, 2.0f);
        FloatBufferTensor result = new FloatBufferTensor(3, 4);
        operations.batchDotProduct(result, a, b, 0, 0, length);
        assertConstant(result, length * 2.0f);
        Assert.assertEquals(length * 2.0f, operations.dotProduct(a.slice(0), b.slice(0), length), 0.01f);

        FloatBufferTensor accumulated = constantMatrix(2, length, 1.0f);
        operations.accumulate(accumulated, constantMatrix(2, length, 2.0f), 0, length);
        assertConstant(accumulated, 3.0f);

        FloatBufferTensor multiplied = constantMatrix(2, length, 3.0f);
        operations.maccumulate(multiplied, constantMatrix(2, length, 2.0f), 0, length);
        assertConstant(multiplied, 6.0f);

        operations.scale(0.5f, multiplied, 0, length);
        assertConstant(multiplied, 3.0f);

        FloatBufferTensor saxpyResult = constantMatrix(1, length, 10.0f);
        operations.saxpy(2.0f, constantMatrix(1, length, 3.0f), saxpyResult, 0, 0, length);
        assertConstant(saxpyResult, 16.0f);
    }

    @Test
    public void panamaSupportsBFloat16MatrixAndConversionOperations() {
        PanamaTensorOperations operations = new PanamaTensorOperations(MachineSpec.VECTOR_TYPE);
        int length = bfloatLength();

        BFloat16BufferTensor a = constantBFloatMatrix(1, length, 1.0f);
        BFloat16BufferTensor b = constantBFloatMatrix(1, length, 2.0f);
        FloatBufferTensor result = new FloatBufferTensor(1, 1);
        operations.batchDotProduct(result, a, b, 0, 0, length);
        Assert.assertEquals(length * 2.0f, result.get(0, 0), length * 0.02f);

        BFloat16BufferTensor accumulated = constantBFloatMatrix(1, length, 1.0f);
        operations.accumulate(accumulated, constantBFloatMatrix(1, length, 2.0f), 0, length);
        assertConstant(accumulated, 3.0f, 0.02f);

        BFloat16BufferTensor multiplied = constantBFloatMatrix(1, length, 3.0f);
        operations.maccumulate(multiplied, constantBFloatMatrix(1, length, 2.0f), 0, length);
        assertConstant(multiplied, 6.0f, 0.02f);

        operations.scale(0.5f, multiplied, 0, length);
        assertConstant(multiplied, 3.0f, 0.02f);

        BFloat16BufferTensor saxpyResult = constantBFloatMatrix(1, length, 10.0f);
        operations.saxpy(2.0f, constantBFloatMatrix(1, length, 3.0f), saxpyResult, 0, 0, length);
        assertConstant(saxpyResult, 16.0f, 0.05f);

        FloatBufferTensor f32 = constantMatrix(1, 32, 1.25f);
        AbstractTensor converted = operations.quantize(f32, DType.BF16, 0, 32);
        Assert.assertEquals(DType.BF16, converted.dType());
        Assert.assertEquals(1.25f, converted.get(0, 0), 0.02f);

        FloatBufferTensor restored = (FloatBufferTensor) operations.quantize(converted, DType.F32, 0, 32);
        Assert.assertEquals(DType.F32, restored.dType());
        Assert.assertEquals(1.25f, restored.get(0, 0), 0.02f);
    }

    private static int f32Length() {
        int vectorLength = FloatVector.SPECIES_PREFERRED.length();
        return Math.max(8, ((vectorLength + 7) / 8) * 8);
    }

    private static int bfloatLength() {
        int vectorLength = jdk.incubator.vector.ShortVector.SPECIES_PREFERRED.length();
        return Math.max(f32Length(), ((vectorLength + 7) / 8) * 8);
    }

    private static FloatBufferTensor vector(float... values) {
        FloatBufferTensor tensor = new FloatBufferTensor(values.length);
        for (int i = 0; i < values.length; i++) tensor.set(values[i], 0, i);
        return tensor;
    }

    private static FloatBufferTensor matrix(float[][] values) {
        FloatBufferTensor tensor = new FloatBufferTensor(values.length, values[0].length);
        for (int row = 0; row < values.length; row++) {
            for (int column = 0; column < values[row].length; column++) tensor.set(values[row][column], row, column);
        }
        return tensor;
    }

    private static FloatBufferTensor constantMatrix(int rows, int columns, float value) {
        FloatBufferTensor tensor = new FloatBufferTensor(rows, columns);
        fill(tensor, value);
        return tensor;
    }

    private static BFloat16BufferTensor constantBFloatMatrix(int rows, int columns, float value) {
        BFloat16BufferTensor tensor = new BFloat16BufferTensor(rows, columns);
        fill(tensor, value);
        return tensor;
    }

    private static void fill(AbstractTensor tensor, float value) {
        int[] cursor = new int[tensor.dims()];
        do {
            tensor.set(value, cursor);
        } while (tensor.iterate(cursor));
    }

    private static void assertMatrix(FloatBufferTensor actual, float[][] expected) {
        for (int row = 0; row < expected.length; row++) {
            for (int column = 0; column < expected[row].length; column++) {
                Assert.assertEquals(expected[row][column], actual.get(row, column), 0.01f);
            }
        }
    }

    private static void assertVector(FloatBufferTensor actual, float... expected) {
        Assert.assertEquals(Arrays.toString(expected), expected.length, actual.shape().last());
        for (int i = 0; i < expected.length; i++) Assert.assertEquals(expected[i], actual.get(0, i), 0.01f);
    }

    private static void assertConstant(AbstractTensor actual, float expected) {
        assertConstant(actual, expected, 0.01f);
    }

    private static void assertConstant(AbstractTensor actual, float expected, float delta) {
        int[] cursor = new int[actual.dims()];
        do {
            Assert.assertEquals(expected, actual.get(cursor), delta);
        } while (actual.iterate(cursor));
    }
}
