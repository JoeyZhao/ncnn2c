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

#include "input.h"


DEFINE_LAYER_CREATOR(Input)



static int _Input_load_param(Layer *ly,const ParamDict *pd) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Input *pinput = (Input*)ly;
    pinput->w = ParamDict_get_int(pd,0, 0);
    pinput->h = ParamDict_get_int(pd,1, 0);
    pinput->c = ParamDict_get_int(pd,2, 0);

    return 0;
}

static int _Input_forward_inplace_mat (Layer *ly,Mat * bottom_top_blob, const Option * opt) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    return 0;
}

void Input_init(Input *pInput) {
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);
    Layer_init(&(pInput->layer));
    pInput->layer.one_blob_only = true;
    pInput->layer.support_inplace = true;
    pInput->layer.support_vulkan = false;
    pInput->layer.load_param = _Input_load_param;
    pInput->layer.Layer_release = Input_deinit;
    pInput->layer.forward_inplace_mat = _Input_forward_inplace_mat;

    return;
}
void Input_deinit(Layer *ly){

    Layer_deinit(ly);

}

