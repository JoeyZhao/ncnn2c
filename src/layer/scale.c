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

#include "scale.h"

DEFINE_LAYER_CREATOR(Scale)

static int _Scale_load_param(Layer *ly, const ParamDict *pd) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Scale *pSc = (Scale *)ly;
    pSc->scale_data_size = ParamDict_get_int(pd, 0, 0);
    pSc->bias_term = ParamDict_get_int(pd, 1, 0);

    if (pSc->scale_data_size == -233)
        ly->one_blob_only = false;

    return 0;
}

static int _Scale_load_model(Layer *ly, const ModelBin *mb) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Scale *pSc = (Scale *)ly;

    if (pSc->scale_data_size == -233)
        return 0;

    // pSc->scale_data = mb.load(pSc->scale_data_size, 1);
    pSc->scale_data = mb->vec_load((struct _ModelBin*)mb, pSc->scale_data_size, 1);
    // if (scale_data.empty())
    if (Mat_empty(&(pSc->scale_data)))
        return -100;

    if (pSc->bias_term) {
        pSc->bias_data = mb->vec_load((struct _ModelBin*)mb, pSc->scale_data_size, 1);
        // if (bias_data.empty())
        if (Mat_empty(&(pSc->bias_data)))
            return -100;
    }

    return 0;
}

static int _Scale_forward_inplace_vector(Layer *ly, vector *bottom_top_blobs, const Option *opt) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Scale *pSc = (Scale *)ly;

    // Mat &bottom_top_blob = bottom_top_blobs[0];
    // const Mat &scale_blob = bottom_top_blobs[1];
    Mat *bottom_top_blob = (Mat *)vector_get_data(bottom_top_blobs, 0);
    const Mat *scale_blob = (Mat *)vector_get_data(bottom_top_blobs, 1);

    int dims = bottom_top_blob->dims;

    if (dims == 1) {
        int w = bottom_top_blob->w;

        float *ptr = (float *)(bottom_top_blob->data);
        float *pscale_blob = (float *)(scale_blob->data);
        float *pbias_data = (float *)(pSc->bias_data.data);
        if (pSc->bias_term) {
            //#pragma omp parallel for num_threads(opt->num_threads)
            for (int i = 0; i < w; i++) {
                ptr[i] = ptr[i] * pscale_blob[i] + pbias_data[i];
            }
        } else {
            //#pragma omp parallel for num_threads(opt->num_threads)
            for (int i = 0; i < w; i++) {
                ptr[i] *= pscale_blob[i];
            }
        }
    }

    if (dims == 2) {
        int w = bottom_top_blob->w;
        int h = bottom_top_blob->h;

        if (pSc->bias_term) {
            //#pragma omp parallel for num_threads(opt->num_threads)
            for (int i = 0; i < h; i++) {
                // float *ptr = bottom_top_blob.row(i);
                float *ptr = Mat_row(bottom_top_blob, i);
                float *pscale_blob = (float *)(scale_blob->data);
                float *pbias_data = (float *)(pSc->bias_data.data);
                float s = pscale_blob[i];
                float bias = pbias_data[i];

                for (int j = 0; j < w; j++) {
                    ptr[j] = ptr[j] * s + bias;
                }
            }
        } else {
            //#pragma omp parallel for num_threads(opt->num_threads)
            for (int i = 0; i < h; i++) {
                // float *ptr = bottom_top_blob.row(i);
                float *ptr = Mat_row(bottom_top_blob, i);
                float *pscale_blob = (float *)(scale_blob->data);
                float s = pscale_blob[i];

                for (int j = 0; j < w; j++) {
                    ptr[j] *= s;
                }
            }
        }
    }

    if (dims == 3) {
        int w = bottom_top_blob->w;
        int h = bottom_top_blob->h;
        int channels = bottom_top_blob->c;
        int size = w * h;

        if (pSc->bias_term) {
            //#pragma omp parallel for num_threads(opt->num_threads)
            for (int q = 0; q < channels; q++) {
                // float *ptr = bottom_top_blob.channel(q);
                Mat mc = Mat_channel(bottom_top_blob, q);
                float *ptr = (float *)mc.data;
                float *pscale_blob = (float *)(scale_blob->data);
                float *pbias_data = (float *)(pSc->bias_data.data);

                float s = pscale_blob[q];
                float bias = pbias_data[q];

                for (int i = 0; i < size; i++) {
                    ptr[i] = ptr[i] * s + bias;
                }
            }
        } else {
            //#pragma omp parallel for num_threads(opt->num_threads)
            for (int q = 0; q < channels; q++) {
                // float *ptr = bottom_top_blob.channel(q);
                // float *ptr = Mat_channel(bottom_top_blob,q);
                Mat mc = Mat_channel(bottom_top_blob, q);
                float *ptr = (float *)mc.data;
                float *pscale_blob = (float *)(scale_blob->data);
                float s = pscale_blob[q];

                for (int i = 0; i < size; i++) {
                    ptr[i] *= s;
                }
            }
        }
    }

    return 0;
}

static int _Scale_forward_inplace_mat(Layer *ly, Mat *bottom_top_blob, const Option *opt) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    // std::vector<Mat> bottom_top_blobs(2);
    // bottom_top_blobs[0] = bottom_top_blob;
    // bottom_top_blobs[1] = scale_data;
    Scale *pSc = (Scale *)ly;
    vector *bottom_top_blobs = vector_create(sizeof(Mat), Mat_init, Mat_deinit);
    vector_resize(bottom_top_blobs, 2);
    vector_set_data(bottom_top_blobs, 0, bottom_top_blob);
    vector_set_data(bottom_top_blobs, 1, &(pSc->scale_data));

    return _Scale_forward_inplace_vector(ly, bottom_top_blobs, opt);
}

void Scale_init(Scale *pScale) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Layer_init(&(pScale->layer));
    pScale->layer.one_blob_only = true;
    pScale->layer.support_inplace = true;
    pScale->layer.Layer_release = Scale_deinit;
    pScale->layer.forward_inplace_vector = _Scale_forward_inplace_vector;
    pScale->layer.forward_inplace_mat = _Scale_forward_inplace_mat;
    pScale->layer.load_model = _Scale_load_model;
    pScale->layer.load_param = _Scale_load_param;
    pScale->scale_data = Mat_default_init();
    pScale->bias_data = Mat_default_init();
}
void Scale_deinit(Layer * ly){
    Scale *pScale = (Scale *)ly;
    Layer_deinit(ly);
    Mat_deinit(&pScale->scale_data);
    Mat_deinit(&pScale->bias_data);

}

