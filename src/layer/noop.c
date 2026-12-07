// Tencent is pleased to support the open source community by making ncnn available.
//
// Copyright (C) 2019 THL A29 Limited, a Tencent company. All rights reserved.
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

#include "noop.h"


DEFINE_LAYER_CREATOR(Noop)


int _Noop_forward_inplace_vector(Layer * ly,vector* /*Mat*/bottom_top_blobs, const Option* opt)
{
    return 0;
}


// Noop::Noop()
// {
//     support_inplace = true;
//     support_vulkan = true;
//     support_packing = true;
// }
void Noop_init(Noop *pthis) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Layer_init(&(pthis->layer));
    pthis->layer.support_vulkan = true;
    pthis->layer.support_inplace = true;
    pthis->layer.support_packing = true;
    pthis->layer.Layer_release = Noop_deinit;
    pthis->layer.forward_inplace_vector = _Noop_forward_inplace_vector;
}
void Noop_deinit(Layer * ly){
    Layer_deinit(ly);
}

