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

#include "softmax.h"
#include <float.h>
#include <math.h>
#include "fp_utils.h"


DEFINE_LAYER_CREATOR(Softmax)



int _Softmax_load_param(Layer *ly,const ParamDict* pd)
{
    Softmax *pthis = (Softmax *)ly;
    pthis->axis = ParamDict_get_int(pd,0, 0);

    // the original softmax handle axis on 3-dim blob incorrectly
    // ask user to regenerate param instead of producing wrong result
    int fixbug0 = ParamDict_get_int(pd,1, 0);
    if (fixbug0 == 0 && pthis->axis != 0)
    {
        fprintf(stderr, "param is too old, please regenerate!\n");
        return -1;
    }

    return 0;
}

int _Softmax_forward_inplace_mat(Layer *ly,Mat* bottom_top_blob, const Option* opt)
{
    // value = exp( value - global max value )
    // sum all value
    // value = value / sum
    Softmax *pthis = (Softmax *)ly;
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    int dims = bottom_top_blob->dims;
    size_t elemsize = bottom_top_blob->elemsize;

    if (dims == 1) // axis == 0
    {
        int w = bottom_top_blob->w;

        float* ptr = (float*)bottom_top_blob->data;

        float max = -FLT_MAX;
        for (int i=0; i<w; i++)
        {
            max = MAX(max, ptr[i]);
        }

        float sum = 0.f;
        for (int i=0; i<w; i++)
        {
            ptr[i] = exp(ptr[i] - max);
            sum += ptr[i];
        }

        for (int i=0; i<w; i++)
        {
            ptr[i] /= sum;
        }

        return 0;
    }

    if (dims == 2 && pthis->axis == 0)
    {
        int w = bottom_top_blob->w;
        int h = bottom_top_blob->h;

        Mat max;
        Mat_vec_create(&max,w, elemsize, opt->workspace_allocator);
        
        if (Mat_empty(&max))
            return -100;
        Mat_fill_by_float(&max,-FLT_MAX);

        for (int i=0; i<h; i++)
        {   float* pmax = (float*)max.data;
            const float* ptr = Mat_row(bottom_top_blob,i);
            for (int j=0; j<w; j++)
            {
                pmax[j] = MAX(pmax[j], ptr[j]);
            }
        }

        Mat sum;
        Mat_vec_create(&sum,w, elemsize, opt->workspace_allocator);
        if (Mat_empty(&sum))
            return -100;
        //sum.fill(0.f);
        Mat_fill_by_float(&sum,0.f);

        for (int i = 0; i<h; i++)
        {   float* pmax = (float*)max.data;
            float* psum = (float*)sum.data;
            float* ptr = Mat_row(bottom_top_blob,i);
            for (int j=0; j<w; j++)
            {
                ptr[j] = exp(ptr[j] - pmax[j]);
                psum[j] += ptr[j];
            }
        }

        for (int i=0; i<h; i++)
        {
            float* psum = (float*)sum.data;
            float* ptr = Mat_row(bottom_top_blob,i);
            for (int j=0; j<w; j++)
            {
                ptr[j] /= psum[j];
            }
        }
        Mat_release(&max);
        Mat_release(&sum);
        return 0;
    }

    if (dims == 2 && pthis->axis == 1)
    {
        int w = bottom_top_blob->w;
        int h = bottom_top_blob->h;

        for (int i=0; i<h; i++)
        {
            float* ptr = Mat_row(bottom_top_blob,i);
            float m = -FLT_MAX;
            for (int j=0; j<w; j++)
            {
                m = MAX(m, ptr[j]);
            }

            float s = 0.f;
            for (int j=0; j<w; j++)
            {
                ptr[j] = exp(ptr[j] - m);
                s += ptr[j];
            }

            for (int j=0; j<w; j++)
            {
                ptr[j] /= s;
            }
        }

        return 0;
    }

    if (dims == 3 && pthis->axis == 0)
    {
        int w = bottom_top_blob->w;
        int h = bottom_top_blob->h;
        int channels = bottom_top_blob->c;
        int size = w * h;

        Mat max = Mat_default_init();
        Mat_image_create(&max,w, h, elemsize, opt->workspace_allocator);
        if (Mat_empty(&max))
            return -100;
        Mat_fill_by_float(&max,-FLT_MAX);
        for (int q=0; q<channels; q++)
        {
            const float* ptr = (float*)Mat_channel(bottom_top_blob,q).data;
            float* pmax = (float*)max.data;
            for (int i=0; i<size; i++)
            {
                pmax[i] = MAX(pmax[i], ptr[i]);
            }
        }

        Mat sum;
        Mat_image_create(&sum,w, h, elemsize,opt->workspace_allocator);
        if (Mat_empty(&sum))
            return -100;
        Mat_fill_by_float(&sum,0.f);
        for (int q=0; q<channels; q++)
        {
            float* ptr = (float*)Mat_channel(bottom_top_blob,q).data;
            float* pmax = (float*)max.data;
            float* psum = (float*)sum.data;

            for (int i=0; i<size; i++)
            {
                ptr[i] = exp(ptr[i] - pmax[i]);
                psum[i] += ptr[i];
            }
        }

        #pragma omp parallel for num_threads(opt->num_threads)
        for (int q=0; q<channels; q++)
        {
            float* psum = (float*)sum.data;
            float* ptr = (float*)Mat_channel(bottom_top_blob,q).data;

            for (int i=0; i<size; i++)
            {
                ptr[i] /= psum[i];
            }
        }
        Mat_release(&max);
        Mat_release(&sum);
        return 0;
    }

    if (dims == 3 && pthis->axis == 1)
    {
        int w = bottom_top_blob->w;
        int h = bottom_top_blob->h;
        int channels = bottom_top_blob->c;

        Mat max;
        Mat_image_create(&max,w, channels, elemsize,opt->workspace_allocator);
        if (Mat_empty(&max))
            return -100;
        Mat_fill_by_float(&max,-FLT_MAX);
        #pragma omp parallel for num_threads(opt->num_threads)
        for (int q=0; q<channels; q++)
        {
            const float* ptr = (float*)Mat_channel(bottom_top_blob,q).data;
            float* maxptr = Mat_row(&max,q);

            for (int i=0; i<h; i++)
            {
                for (int j=0; j<w; j++)
                {
                    maxptr[j] = MAX(maxptr[j], ptr[j]);
                }

                ptr += w;
            }
        }

        Mat sum;
        Mat_image_create(&sum,w, channels, elemsize, opt->workspace_allocator);
        if (Mat_empty(&sum))
            return -100;
        Mat_fill_by_float(&sum,0.f);
        #pragma omp parallel for num_threads(opt->num_threads)
        for (int q=0; q<channels; q++)
        {
            float* ptr = (float*)Mat_channel(bottom_top_blob,q).data;
            float* maxptr = Mat_row(&max,q);
            float* sumptr = Mat_row(&sum,q);

            for (int i=0; i<h; i++)
            {
                for (int j=0; j<w; j++)
                {
                    ptr[j] = exp(ptr[j] - maxptr[j]);
                    sumptr[j] += ptr[j];
                }

                ptr += w;
            }
        }

        #pragma omp parallel for num_threads(opt->num_threads)
        for (int q=0; q<channels; q++)
        {
            float* ptr = (float*)Mat_channel(bottom_top_blob,q).data;
            float* sumptr = Mat_row(&sum,q);

            for (int i=0; i<h; i++)
            {
                for (int j=0; j<w; j++)
                {
                    ptr[j] /= sumptr[j];
                }

                ptr += w;
            }
        }

        return 0;
    }

    if (dims == 3 && pthis->axis == 2)
    {
        int w = bottom_top_blob->w;
        int h = bottom_top_blob->h;
        int channels = bottom_top_blob->c;

        #pragma omp parallel for num_threads(opt->num_threads)
        for (int q=0; q<channels; q++)
        {
            float* ptr = (float*)Mat_channel(bottom_top_blob,q).data;

            for (int i=0; i<h; i++)
            {
                float max = -FLT_MAX;
                for (int j=0; j<w; j++)
                {
                    max = MAX(max, ptr[j]);
                }

                float sum = 0.f;
                for (int j=0; j<w; j++)
                {
                    ptr[j] = exp(ptr[j] - max);
                    sum += ptr[j];
                }

                for (int j=0; j<w; j++)
                {
                    ptr[j] /= sum;
                }

                ptr += w;
            }
        }

        return 0;
    }

    return 0;
}

// _Softmax_Softmax()
// {
//     one_blob_only = true;
//     support_inplace = true;
// }
void Softmax_init(Softmax *pthis) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Layer_init(&(pthis->layer));
    pthis->layer.one_blob_only = true;
    pthis->layer.support_inplace = true;
    pthis->layer.Layer_release = Softmax_deinit;
    pthis->layer.forward_inplace_mat = _Softmax_forward_inplace_mat;
    pthis->layer.load_param = _Softmax_load_param;
}
void Softmax_deinit(Layer *ly) {

    Layer_deinit(ly);
}

