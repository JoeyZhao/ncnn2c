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

#ifndef __VECTOR_H__
#define __VECTOR_H__

#include <string.h>

struct vector_entry {
    int valid;
    unsigned char data[0];
};

typedef struct _vector {
    int elem_size;
    int elem_num;

    int entry_size;
    int space_num;
    int ahead_num;
    void *mem;
    void (*init_func)(void *);
    void (*free_func)(void *);
} vector;

vector *vector_create(int elem_size, void (*init_data)(void*), void (*free_data)(void *));
void vector_release(vector *v);

int vector_resize(vector *v, int new_size);
void vector_remove_data_not_tail(vector *v, int idx);

static inline struct vector_entry *vector_get_entry(const vector *v, int idx) {
    return (struct vector_entry *)((char *)v->mem + v->entry_size * idx);
}

static inline void vector_free_data_resource(vector *v, int idx) {
    struct vector_entry *e = vector_get_entry(v, idx);

    //if (e->valid && v->free_func)
    if (v->free_func)
        v->free_func(e->data);

    e->valid = 0;
}

static inline int vector_set_data(vector *v, int idx, const void *data) {
    struct vector_entry *e = NULL;

    if (idx >= v->elem_num)
        return -1;

    vector_free_data_resource(v, idx);

    e = vector_get_entry(v, idx);
    e->valid = 1;

    memcpy(e->data, data, v->elem_size);

    return 0;
}

static inline int vector_push_data(vector *v, void *data) {
    if (v->elem_num == v->space_num && vector_resize(v, v->elem_num + v->ahead_num) < 0)
        return -1;
    v->elem_num++;
    vector_set_data(v, v->elem_num - 1, data);
    return 0;
}

static inline void *vector_get_data(const vector *v, int idx) {
    if (idx >= v->elem_num)
        return NULL;

    struct vector_entry *e = vector_get_entry(v, idx);

    return e->data;
}

static inline int vector_get_num(const vector *v) {
    return v->elem_num;
}

static inline void vector_remove_by_idx(vector *v, int idx) {
    // the last one
    if (idx == v->elem_num - 1) {
        vector_free_data_resource(v, idx);
        v->elem_num--;

        return;
    }

    vector_remove_data_not_tail(v, idx);
}

int vector_remove_data(vector *v, void *data);
void vector_clear(vector *v);

#endif
