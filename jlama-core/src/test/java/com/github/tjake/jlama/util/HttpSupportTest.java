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

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.BufferedReader;
import java.io.OutputStream;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Map;
import java.util.Optional;
import java.util.zip.GZIPOutputStream;
import org.junit.Assert;
import org.junit.Test;

public class HttpSupportTest {

    @Test
    public void readsGzipResponsesAndSetsAuthAndRangeHeaders() throws Exception {
        byte[] compressed = gzip("first line\nsecond line\n");
        try (LocalHttpServer server = new LocalHttpServer(200, compressed, Map.of("Content-Encoding", "gzip"))) {
            Pair<InputStream, Long> response = HttpSupport.getResponse(
                server.url(),
                Optional.of("secret-token"),
                Optional.of(Pair.of(2L, 7L))
            );

            try (InputStream body = response.left) {
                Assert.assertEquals("first line" + System.lineSeparator() + "second line" + System.lineSeparator(), HttpSupport.readInputStream(body));
            }

            Assert.assertEquals(compressed.length, response.right.longValue());
            Assert.assertTrue(server.request().contains("GET / HTTP/1.1"));
            Assert.assertTrue(server.request().contains("Accept-Encoding: gzip"));
            Assert.assertTrue(server.request().contains("Authorization: Bearer secret-token"));
            Assert.assertTrue(server.request().contains("Range: bytes=2-7"));
        }
    }

    @Test
    public void readsPartialUncompressedResponses() throws Exception {
        byte[] body = "partial response".getBytes(StandardCharsets.UTF_8);
        try (LocalHttpServer server = new LocalHttpServer(206, body, Map.of())) {
            Pair<InputStream, Long> response = HttpSupport.getResponse(server.url(), Optional.empty(), Optional.empty());
            try (InputStream input = response.left) {
                Assert.assertEquals("partial response" + System.lineSeparator(), HttpSupport.readInputStream(input));
            }
            Assert.assertEquals(body.length, response.right.longValue());
            Assert.assertFalse(server.request().contains("Authorization:"));
            Assert.assertFalse(server.request().contains("Range:"));
        }
    }

    @Test
    public void rejectsNonSuccessfulResponses() throws Exception {
        try (LocalHttpServer server = new LocalHttpServer(404, new byte[0], Map.of())) {
            try {
                HttpSupport.getResponse(server.url(), Optional.empty(), Optional.empty());
                Assert.fail("Expected an HTTP error response to be rejected");
            } catch (IOException expected) {
                Assert.assertEquals("HTTP response code: 404 for URL: " + server.url(), expected.getMessage());
            }
        }
    }

    @Test
    public void readsNullAndMultilineInputStreams() throws IOException {
        Assert.assertNull(HttpSupport.readInputStream(null));

        InputStream input = new ByteArrayInputStream("one\ntwo".getBytes(StandardCharsets.UTF_8));
        Assert.assertEquals("one" + System.lineSeparator() + "two" + System.lineSeparator(), HttpSupport.readInputStream(input));
    }

    private static byte[] gzip(String value) throws IOException {
        ByteArrayOutputStream output = new ByteArrayOutputStream();
        try (GZIPOutputStream gzip = new GZIPOutputStream(output)) {
            gzip.write(value.getBytes(StandardCharsets.UTF_8));
        }
        return output.toByteArray();
    }

    private static final class LocalHttpServer implements AutoCloseable {
        private final ServerSocket socket;
        private final int statusCode;
        private final byte[] body;
        private final Map<String, String> headers;
        private volatile String request = "";
        private volatile IOException failure;
        private final Thread worker;

        private LocalHttpServer(int statusCode, byte[] body, Map<String, String> headers) throws IOException {
            this.socket = new ServerSocket(0);
            this.statusCode = statusCode;
            this.body = body;
            this.headers = new HashMap<>(headers);
            this.worker = new Thread(this::serve, "http-support-test-server");
            this.worker.start();
        }

        private String url() {
            return "http://127.0.0.1:" + socket.getLocalPort() + "/";
        }

        private String request() {
            return request;
        }

        private void serve() {
            try (Socket client = socket.accept()) {
                BufferedReader reader = new BufferedReader(new InputStreamReader(client.getInputStream(), StandardCharsets.ISO_8859_1));
                StringBuilder requestBuilder = new StringBuilder();
                String line;
                while ((line = reader.readLine()) != null && !line.isEmpty()) {
                    requestBuilder.append(line).append('\n');
                }
                request = requestBuilder.toString();

                OutputStream output = client.getOutputStream();
                output.write(("HTTP/1.1 " + statusCode + " " + reason(statusCode) + "\r\n").getBytes(StandardCharsets.ISO_8859_1));
                output.write(("Content-Length: " + body.length + "\r\n").getBytes(StandardCharsets.ISO_8859_1));
                for (Map.Entry<String, String> header : headers.entrySet()) {
                    output.write((header.getKey() + ": " + header.getValue() + "\r\n").getBytes(StandardCharsets.ISO_8859_1));
                }
                output.write("Connection: close\r\n\r\n".getBytes(StandardCharsets.ISO_8859_1));
                output.write(body);
                output.flush();
            } catch (IOException e) {
                failure = e;
            }
        }

        @Override
        public void close() throws IOException {
            try {
                worker.join(2000);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IOException("Interrupted while stopping test server", e);
            } finally {
                socket.close();
            }
            if (failure != null) throw failure;
        }

        private static String reason(int statusCode) {
            return switch (statusCode) {
                case 200 -> "OK";
                case 206 -> "Partial Content";
                case 404 -> "Not Found";
                default -> "Response";
            };
        }
    }
}
