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

#ifndef LAYER_PADDING_H
#define LAYER_PADDING_H

#include "layer.h"


typedef struct _Padding{
    Layer layer;

    // -233 = dynamic offset from reference blob
    int top;
    int bottom;
    int left;
    int right;
    int type; // 0=BORDER_CONSTANT 1=BORDER_REPLICATE
    float value;
}Padding;
void Padding_init(Padding *pPadding);
void Padding_deinit(Layer *ly);
#endif // LAYER_PADDING_H
