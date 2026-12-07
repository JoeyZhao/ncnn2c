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

#include "instancenorm.h"
#include <math.h>



DEFINE_LAYER_CREATOR(InstanceNorm)



static int _InstanceNorm_load_param(Layer *ly,const ParamDict* pd)
{
    InstanceNorm *pthis = (InstanceNorm*)ly;
    pthis->channels = ParamDict_get_int(pd,0, 0);
    pthis->eps = ParamDict_get_float(pd,1, 0.001f);
    return 0;
}

static int _InstanceNorm_load_model(Layer *ly,const ModelBin* mb)
{
        InstanceNorm *pthis = (InstanceNorm*)ly;
    //gamma_data = mb.load(channels, 1);
    pthis->gamma_data = mb->vec_load((struct _ModelBin *)mb, pthis->channels, 1);
    //if (gamma_data.empty())
    if (Mat_empty(&(pthis->gamma_data)))
        return -100;

    //beta_data = mb.load(channels, 1);
    pthis->beta_data = mb->vec_load((struct _ModelBin *)mb, pthis->channels, 1);
    //if (beta_data.empty())
    if (Mat_empty(&(pthis->beta_data)))
        return -100;

    return 0;
}

//int InstanceNorm::forward_inplace(Mat& bottom_top_blob, const Option& opt) const
static int _InstanceNorm_forward_inplace_mat(Layer *ly,Mat* bottom_top_blob, const Option* opt)
{
    // x = (x - mean) / (sqrt(var) + eps) * gamma + beta
InstanceNorm *pthis = (InstanceNorm*)ly;
    int w = bottom_top_blob->w;
    int h = bottom_top_blob->h;
    int size = w * h;
    fprintf(stdout, "%s,%s\n", __FILE__, __func__);

    #pragma omp parallel for num_threads(opt->num_threads)
    for (int q=0; q<pthis->channels; q++)
    {
        //float* ptr = bottom_top_blob.channel(q);
        float *ptr = (float *)(Mat_channel(bottom_top_blob, q).data);

        // mean and var
        float sum = 0.f;
        float sqsum = 0.f;
        for (int i=0; i<size; i++)
        {
            sum += ptr[i];
            //sqsum += ptr[i] * ptr[i];
        }
        float mean = sum / size;
        float tmp = 0.f;
        for (int i=0; i<size; i++)
        {
            tmp = ptr[i] - mean;
            sqsum += tmp * tmp;
        }
        float var = sqsum / size;
        // the var maybe minus due to accuracy
        //float var = sqsum / size - mean * mean;

        //float gamma = gamma_data[q];
        //float beta = beta_data[q];
        float* pgamma =(float* ) pthis->gamma_data.data;
        float* pbeta = (float* ) pthis->beta_data.data;
        float gamma = pgamma[q];
        float beta = pbeta[q];

        float a = gamma / (sqrt(var + pthis->eps));
        float b = - mean * a + beta;

        for (int i=0; i<size; i++)
        {
            ptr[i] = ptr[i] * a + b;
        }
    }

    return 0;
}
// InstanceNorm::InstanceNorm()
// {
//     one_blob_only = true;
//     support_inplace = true;
// }
void InstanceNorm_init(InstanceNorm *pthis)
{
Layer_init(&(pthis->layer));
pthis->layer.Layer_release = InstanceNorm_deinit;
pthis->layer.load_param = _InstanceNorm_load_param;
pthis->layer.load_model = _InstanceNorm_load_model;
pthis->layer.forward_inplace_mat = _InstanceNorm_forward_inplace_mat;
pthis->layer.one_blob_only = true;
pthis->layer.support_inplace = true;
pthis->gamma_data = Mat_default_init();
pthis->beta_data = Mat_default_init();


}
void InstanceNorm_deinit(Layer *ly){
    InstanceNorm *pthis = (InstanceNorm*)ly;
    Layer_deinit(ly);
    Mat_release(&(pthis->gamma_data));
    Mat_release(&(pthis->beta_data));

}
