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

#include "pooling.h"
#include <float.h>
#include "layer_type.h"
#include "fp_utils.h"

DEFINE_LAYER_CREATOR(Pooling)



static int _Pooling_load_param(Layer *ly,const ParamDict* pd)
{
    Pooling *pthis = (Pooling *)ly;
    pthis->pooling_type = ParamDict_get_int(pd,0, 0);
    pthis->kernel_w = ParamDict_get_int(pd,1, 0);
    pthis->kernel_h = ParamDict_get_int(pd,11, pthis->kernel_w);
    pthis->stride_w = ParamDict_get_int(pd,2, 1);
    pthis->stride_h = ParamDict_get_int(pd,12, pthis->stride_w);
    pthis->pad_left = ParamDict_get_int(pd,3, 0);
    pthis->pad_right = ParamDict_get_int(pd,14, pthis->pad_left);
    pthis->pad_top = ParamDict_get_int(pd,13, pthis->pad_left);
    pthis->pad_bottom = ParamDict_get_int(pd,15, pthis->pad_top);
    pthis->global_pooling = ParamDict_get_int(pd,4, 0);
    pthis->pad_mode = ParamDict_get_int(pd,5, 0);
    pthis->avgpool_count_include_pad = ParamDict_get_int(pd,6, 0);

    return 0;
}

static int _Pooling_forward_mat(Layer *ly,const Mat* bottom_blob, Mat* top_blob, const Option* opt)
{
    // max value in NxN window
    // avg value in NxN window
    Pooling *pthis = (Pooling *)ly;
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    int w = bottom_blob->w;
    int h = bottom_blob->h;
    int channels = bottom_blob->c;
    size_t elemsize = bottom_blob->elemsize;

//     fprintf(stderr, "Pooling     input %d x %d  pad = %d %d %d %d  ksize=%d %d  stride=%d %d\n", w, h, pad_left, pad_right, pad_top, pad_bottom, kernel_w, kernel_h, stride_w, stride_h);
    if (pthis->global_pooling)
    {
        Mat_vec_create(top_blob,channels, elemsize, opt->blob_allocator);
        if (Mat_empty(top_blob))
            return -100;

        int size = w * h;

        if (pthis->pooling_type == PoolMethod_MAX)
        {
            #pragma omp parallel for num_threads(opt->num_threads)
            for (int q=0; q<channels; q++)
            {
                const float* ptr = (float*)Mat_channel(bottom_blob,q).data;

                float max = ptr[0];
                for (int i=0; i<size; i++)
                {
                    max = MAX(max, ptr[i]);
                }
                //top_blob[q] = max;
                ((float*)top_blob->data)[q] = max;
                
            }
        }
        else if (pthis->pooling_type == PoolMethod_AVE)
        {
            #pragma omp parallel for num_threads(opt->num_threads)
            for (int q=0; q<channels; q++)
            {
                const float* ptr = (float*)Mat_channel(bottom_blob,q).data;

                float sum = 0.f;
                for (int i=0; i<size; i++)
                {
                    sum += ptr[i];
                }

                ((float*)top_blob->data)[q] = sum / size;
            }
        }

        return 0;
    }

    Mat bottom_blob_bordered = Mat_default_init();
    Mat_assignment(&bottom_blob_bordered, bottom_blob);

    float pad_value = 0.f;
    if (pthis->pooling_type == PoolMethod_MAX)
    {
        pad_value = -FLT_MAX;
    }
    else if (pthis->pooling_type == PoolMethod_AVE)
    {
        pad_value = 0.f;
    }

    int wtailpad = 0;
    int htailpad = 0;

    if (pthis->pad_mode == 0) // full padding
    {
        int wtail = (w + pthis->pad_left + pthis->pad_right - pthis->kernel_w) % pthis->stride_w;
        int htail = (h + pthis->pad_top + pthis->pad_bottom - pthis->kernel_h) % pthis->stride_h;

        if (wtail != 0)
            wtailpad = pthis->stride_w - wtail;
        if (htail != 0)
            htailpad = pthis->stride_h - htail;

        Option opt_b = *opt;
        opt_b.blob_allocator = opt->workspace_allocator;
        copy_make_border(bottom_blob, &bottom_blob_bordered, pthis->pad_top, pthis->pad_bottom + htailpad, pthis->pad_left, pthis->pad_right + wtailpad, BORDER_CONSTANT, pad_value, &opt_b);
        if (Mat_empty(&bottom_blob_bordered))
            return -100;

        w = bottom_blob_bordered.w;
        h = bottom_blob_bordered.h;
    }
    else if (pthis->pad_mode == 1) // valid padding
    {
        Option opt_b = *opt;
        opt_b.blob_allocator = opt->workspace_allocator;
        copy_make_border(bottom_blob, &bottom_blob_bordered, pthis->pad_top, pthis->pad_bottom, pthis->pad_left, pthis->pad_right, BORDER_CONSTANT, pad_value, &opt_b);
        if (Mat_empty(&bottom_blob_bordered))
            return -100;

        w = bottom_blob_bordered.w;
        h = bottom_blob_bordered.h;
    }
    else if (pthis->pad_mode == 2) // tensorflow padding=SAME or onnx padding=SAME_UPPER
    {
        int wpad = pthis->kernel_w + (w - 1) / pthis->stride_w * pthis->stride_w - w;
        int hpad = pthis->kernel_h + (h - 1) / pthis->stride_h * pthis->stride_h - h;
        if (wpad > 0 || hpad > 0)
        {
            Option opt_b = *opt;
            opt_b.blob_allocator = opt->workspace_allocator;
            copy_make_border(bottom_blob, &bottom_blob_bordered, hpad / 2, hpad - hpad / 2, wpad / 2, wpad - wpad / 2, BORDER_CONSTANT, pad_value, &opt_b);
            if (Mat_empty(&bottom_blob_bordered))
                return -100;
        }

        w = bottom_blob_bordered.w;
        h = bottom_blob_bordered.h;
    }
    else if (pthis->pad_mode == 3) // onnx padding=SAME_LOWER
    {
        int wpad = pthis->kernel_w + (w - 1) / pthis->stride_w * pthis->stride_w - w;
        int hpad = pthis->kernel_h + (h - 1) / pthis->stride_h * pthis->stride_h - h;
        if (wpad > 0 || hpad > 0)
        {
            Option opt_b = *opt;
            opt_b.blob_allocator = opt->workspace_allocator;
            copy_make_border(bottom_blob, &bottom_blob_bordered, hpad - hpad / 2, hpad / 2, wpad - wpad / 2, wpad / 2, BORDER_CONSTANT, pad_value, &opt_b);
            if (Mat_empty(&bottom_blob_bordered))
                return -100;
        }

        w = bottom_blob_bordered.w;
        h = bottom_blob_bordered.h;
    }

    int outw = (w - pthis->kernel_w) / pthis->stride_w + 1;
    int outh = (h - pthis->kernel_h) / pthis->stride_h + 1;

    Mat_dim_create(top_blob,outw, outh, channels, elemsize, opt->blob_allocator);
    if (Mat_empty(top_blob))
        return -100;

    const int maxk = pthis->kernel_w * pthis->kernel_h;

    // kernel offsets
    // std::vector<int> _space_ofs(maxk);
    // int* space_ofs = &_space_ofs[0];
    vector* _space_ofs = vector_create(sizeof(int), NULL, NULL);
    vector_resize(_space_ofs, maxk);
    int *space_ofs = (int*)vector_get_data(_space_ofs, 0);
    {
        int p1 = 0;
        int p2 = 0;
        int gap = w - pthis->kernel_w;
        for (int i = 0; i < pthis->kernel_h; i++)
        {
            for (int j = 0; j < pthis->kernel_w; j++)
            {
                space_ofs[p1] = p2;
                p1++;
                p2++;
            }
            p2 += gap;
        }
    }

    if (pthis->pooling_type == PoolMethod_MAX)
    {
        #pragma omp parallel for num_threads(opt->num_threads)
        for (int q=0; q<channels; q++)
        {
            const Mat m = Mat_channel(&bottom_blob_bordered,q);
            float* outptr = (float*)Mat_channel(top_blob,q).data;

            for (int i = 0; i < outh; i++)
            {
                for (int j = 0; j < outw; j++)
                {
                    const float* sptr = Mat_row(&m,(i* pthis->stride_h)) + j* pthis->stride_w;

                    float max = sptr[0];

                    for (int k = 0; k < maxk; k++)
                    {
                        float val = sptr[ space_ofs[k] ];
                        max = MAX(max, val);
                    }

                    outptr[j] = max;
                }

                outptr += outw;
            }
        }
    }
    else if (pthis->pooling_type == PoolMethod_AVE)
    {
        #pragma omp parallel for num_threads(opt->num_threads)
        for (int q=0; q<channels; q++)
        {
            const Mat m = Mat_channel(&bottom_blob_bordered,q);
            float* outptr = (float*)Mat_channel(top_blob,q).data;

            for (int i = 0; i < outh; i++)
            {
                for (int j = 0; j < outw; j++)
                {
                    const float* sptr = Mat_row(&m,(i*pthis->stride_h)) + j*pthis->stride_w;

                    float sum = 0;

                    for (int k = 0; k < maxk; k++)
                    {
                        float val = sptr[ space_ofs[k] ];
                        sum += val;
                    }

                    outptr[j] = sum / maxk;
                }

                outptr += outw;
            }

            if (pthis->avgpool_count_include_pad == 0)
            {
                // fix pad
                if (pthis->pad_top != 0)
                {
                    const float scale = (float)pthis->kernel_h / (pthis->kernel_h - pthis->pad_top);
                    Mat tmp = Mat_channel(top_blob,q);
                    outptr = Mat_row(&tmp,0);
                    for (int i = 0; i < outw; i++)
                    {
                        outptr[i] *= scale;
                    }
                }
                if (pthis->pad_bottom + htailpad != 0)
                {
                    const float scale = (float)pthis->kernel_h / (pthis->kernel_h - pthis->pad_bottom - htailpad);
                    Mat tmp = Mat_channel(top_blob,q);
                    outptr = Mat_row(&tmp,(outh - 1));
                    for (int i = 0; i < outw; i++)
                    {
                        outptr[i] *= scale;
                    }
                }
                if (pthis->pad_left != 0)
                {
                    const float scale = (float)pthis->kernel_w / (pthis->kernel_w - pthis->pad_left);

                    outptr = (float*)Mat_channel(top_blob,q).data;
                    for (int i = 0; i < outh; i++)
                    {
                        *outptr *= scale;
                        outptr += outw;
                    }
                }
                if (pthis->pad_right + wtailpad != 0)
                {
                    const float scale = (float)pthis->kernel_w / (pthis->kernel_w - pthis->pad_right - wtailpad);

                    outptr = (float*)Mat_channel(top_blob,q).data;
                    outptr += outw - 1;
                    for (int i = 0; i < outh; i++)
                    {
                        *outptr *= scale;
                        outptr += outw;
                    }
                }
            }
        }
    }
    Mat_release(&bottom_blob_bordered);
    vector_release(_space_ofs);
    return 0;
}

// Pooling::Pooling()
// {
//     one_blob_only = true;
//     support_inplace = false;
// }
void Pooling_init(Pooling *pthis) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Layer_init(&(pthis->layer));
    pthis->layer.one_blob_only = true;
    pthis->layer.support_inplace = false;
    pthis->layer.Layer_release = Pooling_deinit;
    pthis->layer.forward_mat = _Pooling_forward_mat;
    pthis->layer.load_param = _Pooling_load_param;
}
void Pooling_deinit(Layer *ly) {

    Layer_deinit(ly);
}
