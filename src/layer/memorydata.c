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

#include "memorydata.h"



DEFINE_LAYER_CREATOR(MemoryData)



static int _MemoryData_load_param(Layer *ly,const ParamDict* pd)
{
    MemoryData *pthis = (MemoryData*)ly;
    pthis->w = ParamDict_get_int(pd,0, 0);
    pthis->h = ParamDict_get_int(pd,1, 0);
    pthis->c = ParamDict_get_int(pd,2, 0);

    return 0;
}

static int _MemoryData_load_model(Layer *ly,const ModelBin* mb)
{
    MemoryData *pthis = (MemoryData*)ly;

    if (pthis->c != 0)
    {
        //data = mb.load(w, h, c, 1);
        pthis->data = ModelBin_dim_load((ModelBin *)mb, pthis->w, pthis->h, pthis->c, 1);

       
    }
    else if (pthis->h != 0)
    {
        //data = mb.load(w, h, 1);
        pthis->data = ModelBin_image_load((ModelBin *)mb, pthis->w, pthis->h, 1);
    }
    else if (pthis->w != 0)
    {
        //data = mb.load(w, 1);
        pthis->data = mb->vec_load((ModelBin *)mb,pthis->w, 1);
    }
    else // 0 0 0
    {
        //data.create(1);
        Mat_vec_create(&(pthis->data),1,1,NULL);
    }
    //if (data.empty())
    if (Mat_empty(&(pthis->data)))
        return -100;

    return 0;
}

//int MemoryData::forward(const std::vector<Mat>& /*bottom_blobs*/, std::vector<Mat>& top_blobs, const Option& opt) const
static int _MemoryData_forward_vector(Layer *ly,const vector* /*Mat*/ bottom_blobs, vector* /*Mat*/ top_blobs, const Option* opt)
{
    MemoryData *pthis = (MemoryData*)ly;
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    //Mat& top_blob = top_blobs[0];
    //top_blob = data.clone(opt->blob_allocator);
    Mat* top_blob = (Mat* )vector_get_data(top_blobs,0);
    //Mat_release(top_blob); if release??
    *top_blob = Mat_clone(&(pthis->data),opt->blob_allocator);
    //if (top_blob.empty())
    if(Mat_empty(top_blob))
        return -100;

    return 0;
}
// MemoryData::MemoryData()
// {
//     one_blob_only = false;
//     support_inplace = false;
// }
void MemoryData_init(MemoryData *pthis)
{
Layer_init(&(pthis->layer));
pthis->layer.Layer_release = MemoryData_deinit;
pthis->layer.forward_vector = _MemoryData_forward_vector;
pthis->layer.load_model = _MemoryData_load_model;
pthis->layer.load_param = _MemoryData_load_param;
pthis->layer.one_blob_only = false;
pthis->layer.support_inplace = false;
pthis->data = Mat_default_init();


}
void MemoryData_deinit(Layer *ly){
    MemoryData *pthis = (MemoryData*)ly;
    Layer_deinit(ly);
    Mat_release(&(pthis->data));
}

