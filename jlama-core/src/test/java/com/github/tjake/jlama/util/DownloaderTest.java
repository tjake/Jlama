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

import java.lang.reflect.Method;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.Assert;
import org.junit.Test;

public class DownloaderTest {

    @Test
    public void parsesOwnerAndReturnsCachedModel() throws Exception {
        Path root = Files.createTempDirectory("downloader-test-");
        Path model = root.resolve("owner_model");
        Path marker = model.resolve(".finished");
        try {
            Files.createDirectories(model);
            Files.createFile(marker);

            Downloader downloader = new Downloader(root.toString(), "owner/model");
            Assert.assertSame(downloader, downloader.skipWeights());
            Assert.assertSame(downloader, downloader.withBranch("test-branch"));
            Assert.assertSame(downloader, downloader.withAuthToken("token"));
            Assert.assertSame(downloader, downloader.withProgressReporter((name, downloaded, total) -> {}));

            Assert.assertEquals(model.toFile(), downloader.huggingFaceModel());
        } finally {
            Files.deleteIfExists(marker);
            Files.deleteIfExists(model);
            Files.deleteIfExists(root);
        }
    }

    @Test
    public void rejectsModelNamesWithMoreThanTwoParts() {
        try {
            new Downloader("/tmp", "owner/name/variant");
            Assert.fail("Expected an invalid model name to be rejected");
        } catch (IllegalArgumentException expected) {
            Assert.assertEquals("Model must be in the form owner/name", expected.getMessage());
        }
    }

    @Test
    public void resolvesConfiguredAuthTokenWithPropertyPrecedence() throws Exception {
        String previousProperty = System.getProperty("huggingface.auth.token");
        try {
            System.clearProperty("huggingface.auth.token");
            Downloader downloader = new Downloader("/tmp", "model").withAuthToken("instance-token");
            String environmentToken = System.getenv("HF_TOKEN");
            if (environmentToken == null) {
                Assert.assertEquals("instance-token", authToken(downloader));

                System.setProperty("huggingface.auth.token", "property-token");
                Assert.assertEquals("property-token", authToken(downloader));
            } else {
                Assert.assertEquals(environmentToken, authToken(downloader));
            }
        } finally {
            if (previousProperty == null) System.clearProperty("huggingface.auth.token");
            else System.setProperty("huggingface.auth.token", previousProperty);
        }
    }

    private static String authToken(Downloader downloader) throws Exception {
        Method method = Downloader.class.getDeclaredMethod("getAuthToken");
        method.setAccessible(true);
        return (String) method.invoke(downloader);
    }
}
