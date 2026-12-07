// Tencent is pleased to support the open source community by making ncnn available.
//
// Copyright (C) 2017 THL A29 Limited, a Tencent company. All rights reserved.
//
// Licensed under the BSD 3-Clause License (the "License"); you may not use this file except
// in compliance with the License. You may obtain a copy of the License at
//
// https://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software distributed
// under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
// CONDITIONS OF ANY KIND, either express or implied. See the License for the
// specific language governing permissions and limitations under the License.

#ifndef NCNN_LAYER_H
#define NCNN_LAYER_H

#include "vector.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "platform.h"
#include "blob.h"
#include "fp_utils.h"
#include "mat.h"
#include "modelbin.h"
#include "option.h"
#include "paramdict.h"

typedef struct _Layer {

    bool one_blob_only;

    // support inplace inference
    bool support_inplace;

    // support vulkan compute
    bool support_vulkan;

    // accept input blob with packed storage
    bool support_packing;
    // layer type index
    int typeindex;
#if NCNN_STRING
    // layer type name
    // std::string type;
    char type[257];
    // layer name
    // std::string name;
    char name[257];
#endif // NCNN_STRING
    // blob index which this layer needs as input
    // std::vector<int> bottoms;
    vector *bottoms;
    // blob index which this layer produces as output
    // std::vector<int> tops;
    vector *tops;
    // implement inference
    // return 0 if success
    int (*forward_vector)(struct _Layer *ly, const vector *bottom_blobs, vector *top_blobs, const Option *opt);
    int (*forward_mat)(struct _Layer *ly, const Mat *bottom_blob, Mat *top_blob, const Option *opt);

    // implement inplace inference
    // return 0 if success
    int (*forward_inplace_vector)(struct _Layer *ly, vector *bottom_top_blobs, const Option *opt);
    int (*forward_inplace_mat)(struct _Layer *ly, Mat *bottom_top_blob, const Option *opt);
    //   destructor
    void (*Layer_release)(struct _Layer *ly);

    // load layer specific parameter from parsed dict
    // return 0 if success
    int (*load_param)(struct _Layer *ly, const ParamDict *pd);

    // load layer specific weight data from model binary
    // return 0 if success
    int (*load_model)(struct _Layer *ly, const ModelBin *mb);

    // layer implementation specific setup
    // return 0 if success
    int (*create_pipeline)(struct _Layer *ly, const Option *opt);

    // layer implementation specific clean
    // return 0 if success
    int (*destroy_pipeline)(struct _Layer *ly, const Option *opt);
} Layer;
void Layer_init(Layer *ly);
void Layer_deinit(Layer *ly);
// layer factory function
// Layer* (*layer_creator_func)();
typedef Layer *(*layer_creator_func)();
typedef struct _layer_registry_entry {
#if NCNN_STRING
    // layer type name
    const char *name;
#endif // NCNN_STRING
       // layer factory entry
    layer_creator_func creator;
    // Layer* (*layer_creator_func)();
} layer_registry_entry;

#if NCNN_STRING
// get layer type from type name
int layer_to_index(const char *type);
// create layer from type name
Layer *create_layer_type(const char *type);
#endif // NCNN_STRING
// create layer from layer type
Layer *create_layer(int index);

#define DEFINE_LAYER_CREATOR(name)                                                                                     \
    Layer *name##_layer_creator() { name* ly = (name*)malloc(sizeof(name)); memset(ly,0,sizeof(name)); name##_init(ly); return (Layer*)ly;}

#endif // NCNN_LAYER_H
