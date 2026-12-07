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

#include "bias.h"

DEFINE_LAYER_CREATOR(Bias)

static int _Bias_load_param(Layer *ly, const ParamDict *pd) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Bias *pBias = (Bias *)ly;
    pBias->bias_data_size = ParamDict_get_int(pd, 0, 0);

    return 0;
}

static int _Bias_load_model(Layer *ly, const ModelBin *mb) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Bias *pBias = (Bias *)ly;

    pBias->bias_data = mb->vec_load((struct _ModelBin*)mb, pBias->bias_data_size, 1);
    // if (bias_data.empty())
    if (Mat_empty(&(pBias->bias_data)))
        return -100;

    return 0;
}

static int _Bias_forward_inplace_mat(Layer *ly, Mat *bottom_top_blob, const Option *opt) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Bias *pBias = (Bias *)ly;

    int w = bottom_top_blob->w;
    int h = bottom_top_blob->h;
    int channels = bottom_top_blob->c;
    int size = w * h;

    //#pragma omp parallel for num_threads(opt->num_threads)
    for (int q = 0; q < channels; q++) {
        // float *ptr = bottom_top_blob.channel(q);
        Mat mc = Mat_channel(bottom_top_blob, q);
        float *ptr = (float *)mc.data;
        float *pbias_data = (float *)(pBias->bias_data.data);

        float bias = pbias_data[q];

        for (int i = 0; i < size; i++) {
            ptr[i] += bias;
        }
    }

    return 0;
}
void Bias_init(Bias *pBias) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    pBias->layer.one_blob_only = true;
    pBias->layer.support_inplace = true;
    pBias->layer.forward_inplace_mat = _Bias_forward_inplace_mat;
    pBias->layer.load_param = _Bias_load_param;
    pBias->layer.load_model = _Bias_load_model;
    pBias->bias_data = Mat_default_init();
}
void Bias_deinit(Layer *ly){
    Bias* pb=(Bias*)ly;
    Layer_deinit(ly);
    Mat_deinit(&pb->bias_data);
}

