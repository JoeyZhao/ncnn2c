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

#include "relu.h"
DEFINE_LAYER_CREATOR(ReLU)
static int _relu_load_param(Layer *ly, const ParamDict *pd) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    ReLU *rl = (ReLU *)ly;
    rl->slope = ParamDict_get_float(pd, 0, 0.f);
    return 0;
}

static int _relu_forward_inplace_int8(ReLU *rl, Mat *bottom_top_blob, const Option *opt) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    int w = bottom_top_blob->w;
    int h = bottom_top_blob->h;
    int channels = bottom_top_blob->c;
    int size = w * h;

    if (rl->slope == 0.f) {
#pragma omp parallel for num_threads(opt->num_threads)
        for (int q = 0; q < channels; q++) {
            signed char *ptr = (signed char *)(Mat_channel(bottom_top_blob, q).data);

            for (int i = 0; i < size; i++) {
                if (ptr[i] < 0)
                    ptr[i] = 0;
            }
        }
    } else {
        // TODO
        // #pragma omp parallel for num_threads(opt->num_threads)
        // for (int q=0; q<channels; q++)
        // {
        //     float* ptr = bottom_top_blob.channel(q);

        //     for (int i=0; i<size; i++)
        //     {
        //         if (ptr[i] < 0)
        //             ptr[i] *= slope;
        //     }
        // }
    }

    return 0;
}

static int _relu_forward_inplace_mat(Layer *rl, Mat *bottom_top_blob, const Option *opt) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    ReLU *relu = (ReLU *)rl;
    if (bottom_top_blob->elemsize == 1u)
        return relu->forward_inplace_int8(relu, bottom_top_blob, opt);

    int w = bottom_top_blob->w;
    int h = bottom_top_blob->h;
    int channels = bottom_top_blob->c;
    int size = w * h;

    if (relu->slope == 0.f) {
#pragma omp parallel for num_threads(opt->num_threads)
        for (int q = 0; q < channels; q++) {
            float *ptr = (float *)(Mat_channel(bottom_top_blob, q).data);
            for (int i = 0; i < size; i++) {
                if (ptr[i] < 0)
                    ptr[i] = 0;
            }
        }
    } else {
#pragma omp parallel for num_threads(opt->num_threads)
        for (int q = 0; q < channels; q++) {
            float *ptr = (float *)(Mat_channel(bottom_top_blob, q).data);
            for (int i = 0; i < size; i++) {
                if (ptr[i] < 0)
                    ptr[i] *= relu->slope;
            }
        }
    }

    return 0;
}

void ReLU_init(ReLU *rl) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Layer_init(&(rl->layer));
    rl->layer.one_blob_only = true;
    rl->layer.support_inplace = true;
    rl->layer.load_param = _relu_load_param;
    rl->layer.Layer_release = ReLU_deinit;
    rl->layer.forward_inplace_mat = _relu_forward_inplace_mat;
    rl->forward_inplace_int8 = _relu_forward_inplace_int8;
}

void ReLU_deinit(Layer* ly){
    Layer_deinit(ly);
}