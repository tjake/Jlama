package com.github.tjake.jlama.math;

import org.junit.Assert;
import org.junit.Test;

public class FloatConversionsTest {

    @Test
    public void testBFloat16() {
        float[] values = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 123.456f, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN};
        for (float v : values) {
            short bf16 = FloatConversions.float32ToBFloat16(v);
            float v2 = FloatConversions.bFloat16ToFloat32(bf16);
            if (Float.isNaN(v)) {
                Assert.assertTrue(Float.isNaN(v2));
            } else {
                // BFloat16 has 7 bits of mantissa, so it's not very precise
                Assert.assertEquals(v, v2, Math.abs(v) * 0.01f + 0.01f);
            }
        }
    }

    @Test
    public void testBFloat16RoundingAndSentinels() {
        Assert.assertEquals((short) 0x3f80, FloatConversions.float32ToBFloat16(1.0f));
        Assert.assertEquals((short) 0x3f80, FloatConversions.float32ToBFloat16(Float.intBitsToFloat(0x3f808000)));
        Assert.assertEquals((short) 0x3f82, FloatConversions.float32ToBFloat16(Float.intBitsToFloat(0x3f818000)));
        Assert.assertEquals((short) 0x3f81, FloatConversions.float32ToBFloat16(Float.intBitsToFloat(0x3f808001)));
        Assert.assertEquals((short) 0x7f80, FloatConversions.float32ToBFloat16(Float.POSITIVE_INFINITY));
        Assert.assertEquals((short) 0xff80, FloatConversions.float32ToBFloat16(Float.NEGATIVE_INFINITY));
        Assert.assertEquals((short) 0x7f81, FloatConversions.float32ToBFloat16(Float.NaN));

        Assert.assertEquals(1.0f, FloatConversions.bFloat16ToFloat32((short) 0x3f80), 0.0f);
        Assert.assertEquals(-1.0f, FloatConversions.bFloat16ToFloat32((short) 0xbf80), 0.0f);
    }

    @Test
    public void testBFloat16SubnormalAndCarryRounding() {
        Assert.assertEquals((short) 0x0000, FloatConversions.float32ToBFloat16(Float.intBitsToFloat(0x00008000)));
        Assert.assertEquals((short) 0x0002, FloatConversions.float32ToBFloat16(Float.intBitsToFloat(0x00018000)));
        Assert.assertEquals((short) 0x8002, FloatConversions.float32ToBFloat16(Float.intBitsToFloat(0x80018000)));
        Assert.assertEquals((short) 0x7f80, FloatConversions.float32ToBFloat16(Float.MAX_VALUE));

        Assert.assertEquals(Float.intBitsToFloat(0x00010000), FloatConversions.bFloat16ToFloat32((short) 0x0001), 0.0f);
        Assert.assertEquals(Float.intBitsToFloat(0x80010000), FloatConversions.bFloat16ToFloat32((short) 0x8001), 0.0f);
    }

    @Test
    public void testRoundUsesNearestEven() {
        Assert.assertEquals(2, FloatConversions.round(7, 2));
        Assert.assertEquals(1, FloatConversions.round(5, 2));
        Assert.assertEquals(0, FloatConversions.round(2, 2));
        Assert.assertEquals(2, FloatConversions.round(6, 2));
    }

    @Test
    public void testFloat16Alt() {
        short[] rawValues = {0x0000, (short)0x3C00, (short)0xBC00, (short)0x7FFF, (short)0xFFFF};
        for (short raw : rawValues) {
            float v = FloatConversions.float16ToFloat32Alt(raw);
            Assert.assertFalse(Float.isNaN(v));
        }

        Assert.assertEquals(0.0f, FloatConversions.float16ToFloat32Alt((short) 0x0000), 0.0f);
        Assert.assertEquals(1.0f, FloatConversions.float16ToFloat32Alt((short) 0x3C00), 0.0f);
        Assert.assertEquals(-1.0f, FloatConversions.float16ToFloat32Alt((short) 0xBC00), 0.0f);
        Assert.assertTrue(FloatConversions.float16ToFloat32Alt((short) 0x8001) < 0.0f);
    }

    @Test
    public void testFloat16AltZerosAndSubnormals() {
        float negativeZero = FloatConversions.float16ToFloat32Alt((short) 0x8000);

        Assert.assertEquals(Float.floatToRawIntBits(-0.0f), Float.floatToRawIntBits(negativeZero));
        Assert.assertTrue(FloatConversions.float16ToFloat32Alt((short) 0x0001) > 0.0f);
        Assert.assertTrue(FloatConversions.float16ToFloat32Alt((short) 0x03ff) > FloatConversions.float16ToFloat32Alt((short) 0x0001));
    }

    @Test
    public void testIeeeFloat16Addition() {
        Assert.assertEquals((short) 0x4000, FloatConversions.addIeeeFloat16((short) 0x3C00, (short) 0x3C00)); // 1 + 1 = 2
        Assert.assertEquals((short) 0x3E00, FloatConversions.addIeeeFloat16((short) 0x3C00, (short) 0x3800)); // 1 + .5 = 1.5
        Assert.assertEquals((short) 0x0000, FloatConversions.addIeeeFloat16((short) 0xBC00, (short) 0x3C00)); // -1 + 1 = 0
        Assert.assertEquals((short) 0x7C00, FloatConversions.addIeeeFloat16((short) 0x7BFF, (short) 0x7BFF));
        Assert.assertEquals((short) 0x7C00, FloatConversions.addIeeeFloat16((short) 0x7C00, (short) 0x3C00));
        Assert.assertEquals((short) 0x7FFF, FloatConversions.addIeeeFloat16((short) 0x7FFF, (short) 0x3C00));
    }

    @Test
    public void testIeeeFloat16AdditionHandlesZerosOrderingAndNegativeValues() {
        Assert.assertEquals((short) 0x0000, FloatConversions.addIeeeFloat16((short) 0x0000, (short) 0x0000));
        Assert.assertEquals((short) 0x3C00, FloatConversions.addIeeeFloat16((short) 0x3C00, (short) 0x0000));
        Assert.assertEquals((short) 0x3E00, FloatConversions.addIeeeFloat16((short) 0x3800, (short) 0x3C00));
        Assert.assertEquals((short) 0xC000, FloatConversions.addIeeeFloat16((short) 0xBC00, (short) 0xBC00));
    }

    @Test
    public void testIeeeFloat16Subtraction() {
        Assert.assertEquals((short) 0x3400, FloatConversions.subIeeeFloat16((short) 0x3800, (short) 0x3400)); // .5 - .25 = .25
        Assert.assertEquals((short) 0xB400, FloatConversions.subIeeeFloat16((short) 0x3400, (short) 0x3800)); // .25 - .5 = -.25
        Assert.assertEquals((short) 0x4000, FloatConversions.subIeeeFloat16((short) 0x3C00, (short) 0xBC00)); // 1 - -1 = 2
        Assert.assertEquals((short) 0x0000, FloatConversions.subIeeeFloat16((short) 0x3C00, (short) 0x3C00));
    }

    @Test
    public void testIeeeFloat16SubtractionHandlesSubnormalValuesAndSignedZero() {
        Assert.assertEquals((short) 0x0001, FloatConversions.subIeeeFloat16((short) 0x0001, (short) 0x0000));
        Assert.assertEquals((short) 0x0001, FloatConversions.subIeeeFloat16((short) 0x0002, (short) 0x0001));
        Assert.assertEquals((short) 0x8000, FloatConversions.subIeeeFloat16((short) 0x8000, (short) 0x0000));
        Assert.assertEquals((short) 0x0000, FloatConversions.subIeeeFloat16((short) 0x0001, (short) 0x0001));
    }

    @Test
    public void testIeeeFloat16Multiplication() {
        Assert.assertEquals((short) 0x4000, FloatConversions.mulIeeeFloat16((short) 0x3C00, (short) 0x4000)); // 1 * 2 = 2
        Assert.assertEquals((short) 0xBC00, FloatConversions.mulIeeeFloat16((short) 0xC000, (short) 0x3800)); // -2 * .5 = -1
        Assert.assertEquals((short) 0x0000, FloatConversions.mulIeeeFloat16((short) 0x0000, (short) 0x4000));
        Assert.assertEquals((short) 0x7FFF, FloatConversions.mulIeeeFloat16((short) 0x0000, (short) 0x7C00));
        Assert.assertEquals((short) 0xFC00, FloatConversions.mulIeeeFloat16((short) 0x7C00, (short) 0xBC00));
        Assert.assertEquals((short) 0x03FF, FloatConversions.mulIeeeFloat16((short) 0x03FF, (short) 0x3C00));
        Assert.assertEquals((short) 0x7C00, FloatConversions.mulIeeeFloat16((short) 0x7BFF, (short) 0x4000));
    }

    @Test
    public void testIeeeFloat16MultiplicationHandlesSpecialAndBoundaryValues() {
        Assert.assertEquals((short) 0x7FFF, FloatConversions.mulIeeeFloat16((short) 0x7FFF, (short) 0x3C00));
        Assert.assertEquals((short) 0x7C00, FloatConversions.mulIeeeFloat16((short) 0x7C00, (short) 0x7C00));
        Assert.assertEquals((short) 0x43FE, FloatConversions.mulIeeeFloat16((short) 0x3FFF, (short) 0x3FFF));
        Assert.assertEquals((short) 0x0000, FloatConversions.mulIeeeFloat16((short) 0x0400, (short) 0x0400));
    }
}
