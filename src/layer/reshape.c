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

#include "reshape.h"

DEFINE_LAYER_CREATOR(Reshape)



static int _Reshape_load_param(Layer *ly, const ParamDict* pd)
{

    //w = pd.get(0, -233);
    //h = pd.get(1, -233);
    //c = pd.get(2, -233);
    //permute = pd.get(3, 0);

    //ndim = 3;
	Reshape *pRe = (Reshape *)ly;
    pRe->w = ParamDict_get_int(pd,0, -233);
    pRe->h = ParamDict_get_int(pd,1, -233);
    pRe->c = ParamDict_get_int(pd,2, -233);
    pRe->permute = ParamDict_get_int(pd,3, 0);

    pRe->ndim = 3;
    if (pRe->c == -233)
        pRe->ndim = 2;
    if (pRe->h == -233)
        pRe->ndim = 1;
    if (pRe->w == -233)
        pRe->ndim = 0;

    return 0;
}

//int Reshape::forward(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const
static int _Reshape_forward_mat(Layer *ly, const Mat* bottom_blob, Mat* top_blob, const Option* opt)
{
    //size_t elemsize = bottom_blob->elemsize;
    //int total = bottom_blob->w * bottom_blob->h * bottom_blob->c;
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    Reshape *pRe = (Reshape *)ly;
    size_t elemsize = bottom_blob->elemsize;
    int total = bottom_blob->w * bottom_blob->h * bottom_blob->c;
    if (pRe->ndim == 1)
    {
        int _w = pRe->w;

        if (_w == 0)
            _w = bottom_blob->w;

        if (_w == -1)
            _w = total;

        if (pRe->permute == 1)
        {
            // top_blob->create(_w, elemsize, opt->blob_allocator);
            // if (top_blob.empty())
            Mat_vec_create(top_blob,_w, elemsize, opt->blob_allocator);
            if (Mat_empty(top_blob))
                return -100;

            // c-h-w to h-w-c
            float* ptr = (float*)top_blob->data;
            for (int i=0; i<bottom_blob->h; i++)
            {
                for (int j=0; j<bottom_blob->w; j++)
                {
                    for (int p=0; p<bottom_blob->c; p++)
                    {
                        //const float* bptr = bottom_blob.channel(p);
                        const float *bptr = (float *)(Mat_channel(bottom_blob, p).data);
                        *ptr++ = bptr[i*bottom_blob->w + j];
                    }
                }
            }
        }
        else
        {
            //top_blob = bottom_blob.reshape(_w, opt->blob_allocator);
            *top_blob = Mat_vec_reshape(bottom_blob,_w, opt->blob_allocator);
        }
    }
    else if (pRe->ndim == 2)
    {
        int _w = pRe->w;
        int _h = pRe->h;

        if (_w == 0)
            _w = bottom_blob->w;
        if (_h == 0)
            _h = bottom_blob->h;

        if (_w == -1)
            _w = total / _h;
        if (_h == -1)
            _h = total / _w;

        //top_blob = bottom_blob.reshape(_w, _h, opt->blob_allocator);
        *top_blob = Mat_dim_reshape(bottom_blob,_w, _h, 1, opt->blob_allocator);
    }
    else if (pRe->ndim == 3)
    {
        int _w = pRe->w;
        int _h = pRe->h;
        int _c = pRe->c;

        if (_w == 0)
            _w = bottom_blob->w;
        if (_h == 0)
            _h = bottom_blob->h;
        if (_c == 0)
            _c = bottom_blob->c;

        if (_w == -1)
            _w = total / _c / _h;
        if (_h == -1)
            _h = total / _c / _w;
        if (_c == -1)
            _c = total / _h / _w;

        //top_blob = bottom_blob.reshape(_w, _h, _c, opt->blob_allocator);
        *top_blob = Mat_dim_reshape(bottom_blob,_w, _h, _c, opt->blob_allocator);
    }

    //if (top_blob.empty())
    if (Mat_empty(top_blob))
        return -100;

    return 0;
}
// Reshape::Reshape()
// {
//     one_blob_only = true;
//     support_inplace = false;
// }
void Reshape_init(Reshape *pReshape) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Layer_init(&(pReshape->layer));
    pReshape->layer.one_blob_only = true;
    pReshape->layer.support_inplace = false;
    pReshape->layer.Layer_release = Reshape_deinit;
    pReshape->layer.forward_mat = _Reshape_forward_mat;
    pReshape->layer.load_param = _Reshape_load_param;
}
void Reshape_deinit(Layer * ly){
    //Reshape *pReshape = (Reshape *)ly;
    Layer_deinit(ly);
}
