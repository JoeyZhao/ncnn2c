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

#include "split.h"


DEFINE_LAYER_CREATOR(Split)



//int Split::forward(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& /*opt*/) const
static int _Split_forward_vector(Layer * ly, const vector * /*Mat*/ bottom_blobs, vector * /*Mat*/ top_blobs,const Option *opt)
    
{
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    //const Mat& bottom_blob = bottom_blobs[0];
    const Mat* bottom_blob = (Mat*)vector_get_data(bottom_blobs,0);
    //for (size_t i=0; i<top_blobs.size(); i++)
    for (size_t i=0; i<vector_get_num(top_blobs); i++)
    {
        //top_blobs[i] = bottom_blob;
        Mat* dest = (Mat*)vector_get_data(top_blobs,i);
        Mat_assignment(dest,bottom_blob);

    }

    return 0;
}

#if NCNN_VULKAN
int Split::forward(const std::vector<VkMat>& bottom_blobs, std::vector<VkMat>& top_blobs, VkCompute& /*cmd*/, const Option& /*opt*/) const
{
//     fprintf(stderr, "Split::forward %p\n", bottom_blobs[0].buffer());

    const VkMat& bottom_blob = bottom_blobs[0];
    for (size_t i=0; i<top_blobs.size(); i++)
    {
        top_blobs[i] = bottom_blob;
    }

    return 0;
}
#endif // NCNN_VULKAN

// Split::Split()
// {
//     one_blob_only = false;
//     support_inplace = false;
//     support_vulkan = true;
//     support_packing = true;
// }

void Split_init(Split * pSp)    
{
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Layer_init(&(pSp->layer));
    pSp->layer.one_blob_only = false;
    pSp->layer.support_inplace = false;
    pSp->layer.support_vulkan = true;
    pSp->layer.support_packing = true;
    pSp->layer.Layer_release = Split_deinit;
    pSp->layer.forward_vector = _Split_forward_vector;
}
void Split_deinit(Layer * ly){

    Layer_deinit(ly);
}
