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
package com.github.tjake.jlama.util;

import org.junit.Assert;
import org.junit.Test;

public class PairTest {

    @Test
    public void createsPairAndExposesBothValues() {
        Pair<String, Integer> pair = Pair.of("left", 42);

        Assert.assertEquals("left", pair.left);
        Assert.assertEquals(Integer.valueOf(42), pair.right);
        Assert.assertEquals("left", pair.left());
        Assert.assertEquals(Integer.valueOf(42), pair.right());
        Assert.assertEquals("(left,42)", pair.toString());
    }

    @Test
    public void comparesValuesAndHandlesNulls() {
        Pair<String, Integer> pair = Pair.of("left", 42);
        Pair<String, Integer> equal = Pair.of("left", 42);

        Assert.assertEquals(pair, equal);
        Assert.assertEquals(equal, pair);
        Assert.assertEquals(pair.hashCode(), equal.hashCode());
        Assert.assertNotEquals(pair, Pair.of("other", 42));
        Assert.assertNotEquals(pair, Pair.of("left", 7));
        Assert.assertNotEquals(null, pair);
        Assert.assertNotEquals("left", pair);

        Pair<String, Integer> nullPair = Pair.of(null, null);
        Assert.assertEquals(nullPair, Pair.of(null, null));
        Assert.assertEquals(961, nullPair.hashCode());
        Assert.assertEquals("(null,null)", nullPair.toString());
    }
}
