/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * License); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * AS IS BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/*
 * Copyright (c) 2019, Open AI Lab
 * Author: haitao@openailab.com
 */

#include <string.h>

#include "vector.h"
#include <stdlib.h>
vector *vector_create(int elem_size, void (*init_data)(void*), void (*free_data)(void *)) {
    vector *v = (vector *)malloc(sizeof(vector));

    if (v == NULL)
        return NULL;

    v->elem_num = 0;
    v->elem_size = elem_size;
    v->init_func = init_data;
    v->free_func = free_data;
    v->entry_size = elem_size + sizeof(struct vector_entry);
    v->ahead_num = 8;
    v->space_num = v->ahead_num;
    v->mem = malloc(v->entry_size * v->space_num);
    memset(v->mem, 0, v->entry_size * v->space_num);

    for (int i = 0; i < v->space_num; i++) {
        struct vector_entry *e = vector_get_entry(v, i);
        e->valid = 0;
        if (v->init_func) {
            v->init_func(e->data);
        }
        e->valid = 0;
    }

    return v;
}

int vector_resize(vector *v, int new_size) {
    void *new_mem;

    /* need to free the reduced element */
    if (new_size <= v->elem_num) {
        for (int i = v->elem_num - 1; i > new_size - 1; i--)
            vector_remove_by_idx(v, i);
        return 0;
    }

    if (new_size <= v->space_num) {
        v->elem_num = new_size;
        return 0;
    }

    new_mem = realloc(v->mem, new_size * v->entry_size);
    if (new_mem == NULL)
        return -1;

    v->mem = new_mem;

    for (int i = v->space_num; i < new_size; i++) {
        struct vector_entry *e = vector_get_entry(v, i);
        e->valid = 0;
        if (v->init_func) {
            v->init_func((void*)e->data);
        }
    }

    v->elem_num = new_size;
    v->space_num = new_size;

    return 0;
}

void vector_remove_data_not_tail(vector *v, int idx) {
    struct vector_entry *e = NULL;
    void *ptr;
    int cpy_number;

    vector_free_data_resource(v, idx);

    ptr = (char *)v->mem + idx * v->entry_size;
    cpy_number = v->elem_num - 1 - idx;

    memmove(ptr, (char *)ptr + v->entry_size, cpy_number * v->entry_size);

    v->elem_num--;

    // clear the valid flag
    e = vector_get_entry(v, v->elem_num);
    e->valid = 0;
}

int vector_remove_data(vector *v, void *data) {
    int n = v->elem_num;
    int idx;

    for (idx = 0; idx < n; idx++) {
        void *content = vector_get_data(v, idx);

        if (memcmp(content, data, v->elem_size) == 0)
            break;
    }

    if (idx == n)
        return -1;

    vector_remove_by_idx(v, idx);

    return 0;
}

void vector_release(vector *v) {
    for (int i = 0; i < v->elem_num; i++) {
        vector_free_data_resource(v, i);
    }

    free(v->mem);
    free(v);
}

void vector_clear(vector *v)
{
    for (int i = 0; i < v->elem_num; i++) {
        vector_free_data_resource(v, i);
    }
    free(v->mem);
    v->elem_num = 0;
    v->space_num = v->ahead_num;
    v->mem = malloc(v->entry_size * v->space_num);

    for (int i = 0; i < v->space_num; i++) {
        struct vector_entry *e = vector_get_entry(v, i);
        e->valid = 0;
    }
}