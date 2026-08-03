/*
 * Copyright 2024 T Jake Luciani
 *
 * The Jlama Project licenses this file to you under the Apache License,
 * version 2.0 (the "License"); you may not use this file except in compliance
 * with the License. You may obtain a copy of the License at:
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */
package com.github.tjake.jlama.net.openai;

import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import org.junit.jupiter.api.Test;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;

class ModelsApiTest {
    private final MockMvc mockMvc = MockMvcBuilders.standaloneSetup(new OpenAIChatService()).build();

    @Test
    void listsTheAvailableJlamaModel() throws Exception {
        mockMvc.perform(get("/models"))
            .andExpect(status().isOk())
            .andExpect(jsonPath("$.object").value("list"))
            .andExpect(jsonPath("$.data[0].id").value("jlama"))
            .andExpect(jsonPath("$.data[0].object").value("model"))
            .andExpect(jsonPath("$.data[0].owned_by").value("jlama"));
    }
}
