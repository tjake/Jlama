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

import org.junit.Assert;
import org.junit.Test;

public class ActivationFunctionTest {

    @Test
    public void evaluatesSiluAcrossPositiveNegativeAndZeroInputs() {
        Assert.assertEquals(0.0f, ActivationFunction.eval(ActivationFunction.Type.SILU, 0.0f), 0.0f);
        Assert.assertEquals(0.7310586f, ActivationFunction.eval(ActivationFunction.Type.SILU, 1.0f), 1e-6f);
        Assert.assertEquals(-0.2689414f, ActivationFunction.eval(ActivationFunction.Type.SILU, -1.0f), 1e-6f);
        Assert.assertEquals(1.7615942f, ActivationFunction.eval(ActivationFunction.Type.SILU, 2.0f), 1e-6f);
    }

    @Test
    public void evaluatesTanhWithExpectedOddSymmetry() {
        float positive = ActivationFunction.eval(ActivationFunction.Type.TANH, 1.5f);
        float negative = ActivationFunction.eval(ActivationFunction.Type.TANH, -1.5f);

        Assert.assertEquals((float) Math.tanh(1.5), positive, 1e-6f);
        Assert.assertEquals(-positive, negative, 1e-6f);
        Assert.assertEquals(0.0f, ActivationFunction.eval(ActivationFunction.Type.TANH, 0.0f), 0.0f);
    }

    @Test
    public void evaluatesGeluAndPytorchTanhGelu() {
        float[] inputs = { -2.0f, -1.0f, 0.0f, 1.0f, 2.0f };

        for (float input : inputs) {
            float expected = geluTanhApproximation(input);
            float gelu = ActivationFunction.eval(ActivationFunction.Type.GELU, input);
            float pytorchGelu = ActivationFunction.eval(ActivationFunction.Type.GELU_PYTORCH_TANH, input);

            Assert.assertEquals(expected, gelu, 1e-6f);
            Assert.assertEquals(gelu, pytorchGelu, 0.0f);
        }
    }

    private static float geluTanhApproximation(float x) {
        return (float) (0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * Math.pow(x, 3)))));
    }
}
