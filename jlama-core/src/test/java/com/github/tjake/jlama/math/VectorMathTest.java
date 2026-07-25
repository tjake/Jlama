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
package com.github.tjake.jlama.math;

import com.github.tjake.jlama.tensor.FloatBufferTensor;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.atomic.AtomicIntegerArray;
import org.junit.Assert;
import org.junit.Test;

public class VectorMathTest {

    @Test
    public void pforExecutesEveryIndexInRange() {
        AtomicIntegerArray calls = new AtomicIntegerArray(6);

        VectorMath.pfor(2, 5, calls::incrementAndGet);

        Assert.assertEquals(0, calls.get(0));
        Assert.assertEquals(0, calls.get(1));
        Assert.assertEquals(1, calls.get(2));
        Assert.assertEquals(1, calls.get(3));
        Assert.assertEquals(1, calls.get(4));
        Assert.assertEquals(0, calls.get(5));
    }

    @Test
    public void pchunkHandlesSingleChunkAndRemainder() {
        List<String> singleChunk = Collections.synchronizedList(new ArrayList<>());
        VectorMath.pchunk(4, 3, (offset, length) -> singleChunk.add(offset + ":" + length), 1);
        Assert.assertEquals(Collections.singletonList("4:3"), singleChunk);

        List<String> chunks = Collections.synchronizedList(new ArrayList<>());
        VectorMath.pchunk(10, 10, (offset, length) -> chunks.add(offset + ":" + length), 3);

        List<String> expected = List.of("10:3", "13:3", "16:4");
        Collections.sort(chunks);
        Assert.assertEquals(expected, chunks);
    }

    @Test
    public void softMaxProducesNormalizedProbabilities() {
        FloatBufferTensor tensor = tensor(1.0f, 2.0f, 3.0f);

        VectorMath.softMax(tensor, 0, 3);

        assertTensorEquals(new float[] { 0.09003057f, 0.24472848f, 0.66524094f }, tensor, 1e-6f);
    }

    @Test
    public void l1normalizeNormalizesByAbsoluteValues() {
        float[] values = { 1.0f, -2.0f, 3.0f };

        VectorMath.l1normalize(values);

        Assert.assertArrayEquals(new float[] { 1.0f / 6.0f, -2.0f / 6.0f, 3.0f / 6.0f }, values, 1e-6f);
    }

    @Test
    public void l2normalizeNormalizesArraysAndTensors() {
        float[] values = { 3.0f, 4.0f };
        FloatBufferTensor tensor = tensor(3.0f, 4.0f);

        VectorMath.l2normalize(values);
        VectorMath.l2normalize(tensor);

        Assert.assertArrayEquals(new float[] { 0.6f, 0.8f }, values, 1e-6f);
        assertTensorEquals(new float[] { 0.6f, 0.8f }, tensor, 1e-6f);
    }

    @Test
    public void cosineSimilarityUsesBothVectorMagnitudes() {
        Assert.assertEquals(0.8f, VectorMath.cosineSimilarity(new float[] { 1.0f, 2.0f }, new float[] { 2.0f, 1.0f }), 1e-6f);
        Assert.assertEquals(0.0f, VectorMath.cosineSimilarity(new float[] { 1.0f, 0.0f }, new float[] { 0.0f, 2.0f }), 1e-6f);
    }

    @Test
    public void outerProductProducesRowMajorProducts() {
        Assert.assertArrayEquals(
            new float[] { 3.0f, 4.0f, 5.0f, 6.0f, 8.0f, 10.0f },
            VectorMath.outerProduct(new float[] { 1.0f, 2.0f }, new float[] { 3.0f, 4.0f, 5.0f }),
            0.0f
        );
    }

    @Test
    public void precomputeFreqsCisBuildsRotaryFrequencies() {
        float[][] frequencies = VectorMath.precomputeFreqsCis(4, 3, 10000.0, 1.0);

        Assert.assertEquals(6, frequencies.length);
        Assert.assertArrayEquals(new float[] { 1.0f, 0.0f }, frequencies[0], 1e-6f);
        Assert.assertArrayEquals(new float[] { 1.0f, 0.0f }, frequencies[1], 1e-6f);
        Assert.assertArrayEquals(new float[] { (float) Math.cos(1.0), (float) Math.sin(1.0) }, frequencies[2], 1e-6f);
        Assert.assertArrayEquals(new float[] { (float) Math.cos(0.01), (float) Math.sin(0.01) }, frequencies[3], 1e-6f);
        Assert.assertArrayEquals(new float[] { (float) Math.cos(2.0), (float) Math.sin(2.0) }, frequencies[4], 1e-6f);
        Assert.assertArrayEquals(new float[] { (float) Math.cos(0.02), (float) Math.sin(0.02) }, frequencies[5], 1e-6f);
    }

    private static FloatBufferTensor tensor(float... values) {
        FloatBufferTensor tensor = new FloatBufferTensor(values.length);
        for (int i = 0; i < values.length; i++) tensor.set(values[i], 0, i);
        return tensor;
    }

    private static void assertTensorEquals(float[] expected, FloatBufferTensor actual, float delta) {
        for (int i = 0; i < expected.length; i++) Assert.assertEquals(expected[i], actual.get(0, i), delta);
    }
}
