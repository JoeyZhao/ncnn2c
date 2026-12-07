// Tencent is pleased to support the open source community by making ncnn
// available.
//
// Copyright (C) 2019 THL A29 Limited, a Tencent company. All rights reserved.
//
// Licensed under the BSD 3-Clause License (the "License"); you may not use this
// file except in compliance with the License. You may obtain a copy of the
// License at
//
// https://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
// WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
// License for the specific language governing permissions and limitations under
// the License.

#include "option.h"
#include "stdio.h"

Option Option_init() {
    Option option;
    option.lightmode = 1;
    option.num_threads = 1; // TODO: get_cpu_count();
    option.blob_allocator = 0;
    option.workspace_allocator = 0;

    option.use_winograd_convolution = 1;
    option.use_sgemm_convolution = 1;
    option.use_int8_inference = 1;
    option.use_vulkan_compute = 0; // TODO enable me

    option.use_fp16_packed = 1;
    option.use_fp16_storage = 1;
    option.use_fp16_arithmetic = 0;
    option.use_int8_storage = 1;
    option.use_int8_arithmetic = 0;

    option.use_packing_layout = 0;

    // sanitize
    if (option.num_threads <= 0)
        option.num_threads = 1;

    return option;
}
void Option_deinit() {}