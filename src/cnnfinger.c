#include"cnnfinger.h"
#include "vector.h"
#if (defined _WIN32)
#include <string.h>
#else
#include <strings.h>
#endif
#include "mat.h"
#include "net.h"
// typedef struct _cnnFinger {
//     char  inputlayer[255];
//     char outputlayer[255];
// 	int embing_size;
// //	void * detector;
// 	Net cnnNet;
// }cnnFinger;
typedef struct _cnnFinger {
    char  inputlayer[3][255];
    char outputlayer[3][255];
	int embing_size;
	int inputlayernum;
    int outputlayernum;
//	void * detector;
	Net cnnNet;
    int NetStatus;
}cnnFinger;

cnnfinger_handle cnnfinger_init(const char* model_path, const char* model_name, const char *inputname, const char *outputname, int embing_size){
    cnnFinger* pcnnFinger = malloc(sizeof(cnnFinger));
    memset(pcnnFinger, 0 , sizeof(cnnFinger));
    Net_init(&(pcnnFinger->cnnNet));
    char protopath[255];
    char modelpath[255];
#if (defined __linux)
    sprintf(protopath,"%s/%s.param",model_path,model_name);
    sprintf(modelpath,"%s/%s.bin",model_path,model_name);
#else
	sprintf(protopath, "%s\\%s.param", model_path, model_name);
	sprintf(modelpath, "%s\\%s.bin", model_path, model_name);
#endif
    Net_load_param_protopath(&(pcnnFinger->cnnNet),protopath);
    Net_load_model_modelpath(&(pcnnFinger->cnnNet),modelpath);

    strcpy(pcnnFinger->inputlayer,inputname);
    strcpy(pcnnFinger->outputlayer,outputname);
    pcnnFinger->embing_size = embing_size;
    return (cnnfinger_handle)pcnnFinger;
}
void cnnfinger_deinit(cnnfinger_handle cf){
    cnnFinger* pcnnFinger = (cnnFinger*)(cf);
    Net_deinit(&(pcnnFinger->cnnNet));
	free(cf);
    return;

}

cnnfinger_handle cnnfinger_init2(const char* model_path, const char* model_name, const char *inputname1, const char *inputname2, const char *inputname3, const char *outputname1,const char *outputname2, const char *outputname3,  int embing_size){
    cnnFinger* pcnnFinger = (cnnFinger* )malloc(sizeof(cnnFinger));
    memset(pcnnFinger, 0 , sizeof(cnnFinger));
    Net_init(&(pcnnFinger->cnnNet));
    char protopath[255];
    char modelpath[255];
#ifdef _WIN32
	sprintf(protopath, "%s\\%s.param", model_path, model_name);
	sprintf(modelpath, "%s\\%s.bin", model_path, model_name);
#else
	sprintf(protopath, "%s/%s.param", model_path, model_name);
	sprintf(modelpath, "%s/%s.bin", model_path, model_name);
#endif
    // Net_load_param_protopath(&(pcnnFinger->cnnNet),protopath);
    // Net_load_model_modelpath(&(pcnnFinger->cnnNet),modelpath);
	int ret_para = Net_load_param_protopath(&(pcnnFinger->cnnNet),protopath);
	int ret_model = Net_load_model_modelpath(&(pcnnFinger->cnnNet),modelpath);
	pcnnFinger->NetStatus = 1;

	pcnnFinger->inputlayernum = 0;
	if (NULL != inputname1)
	{
		strcpy(pcnnFinger->inputlayer[0], inputname1);
		pcnnFinger->inputlayernum = pcnnFinger->inputlayernum + 1;
	}
	if (NULL != inputname2)
	{
		strcpy(pcnnFinger->inputlayer[1], inputname2);
		pcnnFinger->inputlayernum = pcnnFinger->inputlayernum + 1;
	}
	if (NULL != inputname3)
	{
		strcpy(pcnnFinger->inputlayer[2], inputname3);
		pcnnFinger->inputlayernum = pcnnFinger->inputlayernum + 1;
	}

    pcnnFinger->outputlayernum=0;
    if(NULL!=outputname1)
    {
        strcpy(pcnnFinger->outputlayer[0],outputname1);
        pcnnFinger->outputlayernum=pcnnFinger->outputlayernum+1;
    }
    if(NULL!=outputname2)
    {
        strcpy(pcnnFinger->outputlayer[1],outputname2);
        pcnnFinger->outputlayernum=pcnnFinger->outputlayernum+1;
    }
    if(NULL!=outputname3)
    {
        strcpy(pcnnFinger->outputlayer[2],outputname3);
        pcnnFinger->outputlayernum=pcnnFinger->outputlayernum+1;
    }
    
    pcnnFinger->embing_size = embing_size;
	if (ret_para != 0 || ret_model != 0)
	{
		pcnnFinger->NetStatus = -1;
		Net_deinit(&(pcnnFinger->cnnNet));
		free (pcnnFinger);
		pcnnFinger = NULL;
	}
    return (cnnfinger_handle)pcnnFinger;
}

extern int recursion_cnt;
int  cnnfinger_get_mat_feature(cnnfinger_handle cf,const Mat* bgr,void**buf,int *buflenth){}
int  cnnfinger_get_raw_feature(cnnfinger_handle cf,void* inbuf,int inbuf_x,int inbuf_y,void**outbuf,int *outbuflenth)
{
    //ncnn::Mat in = ncnn::Mat(x, y, 1, data);
    Mat in = Mat_external_dim_init(inbuf_x, inbuf_y, 1, inbuf,4U,0);
    cnnFinger* pcnnFinger = (cnnFinger*)(cf);
    Extractor ex = Net_create_extractor(&pcnnFinger->cnnNet);
    Extractor_set_light_mode(&ex,true);
    Extractor_input_blob_name(&ex,pcnnFinger->inputlayer,&in);
    // cout << "input size:" << in.w*in.h*in.c << endl;
    //Mat out = Mat_default_init();
    Mat* out = NULL;
    Extractor_extract_blob_name(&ex,pcnnFinger->outputlayer,&out);

    // cout << "output size:" << out.w*out.h*out.c << endl;

    float* feature = (float*)malloc(out->w * out->h * out->c* sizeof(float));
    float* poutdata = (float*)out->data;

    for (int j = 0; j < out->cstep * out->c; j++) {
        feature[j] = poutdata[j];
    }
    *outbuflenth = out->cstep * out->c * sizeof(float);
    *outbuf = feature;
    Extractor_deinit(&ex);
    return 0;
}
int  cnnfinger_get_raw_feature2(cnnfinger_handle cf, inputdata* inbuf,void**outbuf,int *out1lenth,int *out2lenth,int *out3lenth)
{
	cnnFinger* pcnnFinger = (cnnFinger*)(cf);
	Extractor ex = Net_create_extractor(&pcnnFinger->cnnNet);
	Extractor_set_light_mode(&ex,true);

	Mat in1;
	Mat in2;
	Mat in3;

	for (int i = 0; i < pcnnFinger->inputlayernum; ++i)
	{
		Mat in = Mat_default_init();
		if (inbuf->type[i] == 1)
		{
			//Mat_vec_create(&in,(inbuf->data[i].width) * (inbuf->data[i].height) * (inbuf->data[i].channel),4u,inbuf->data[i].data);
            in = Mat_external_vec_init((inbuf->data[i].width) * (inbuf->data[i].height) * (inbuf->data[i].channel),inbuf->data[i].data,4u,NULL);
            // ncnn::Mat((inbuf->data[i].width) * (inbuf->data[i].height) * (inbuf->data[i].channel), inbuf->data[i].data);
		}	
		else if(inbuf->type[i] == 3)
		{
			//Mat_image_create(&in,inbuf->data[i].width, inbuf->data[i].height, inbuf->data[i].channel, inbuf->data[i].data);
            in = Mat_external_dim_init(inbuf->data[i].width, inbuf->data[i].height, inbuf->data[i].channel, inbuf->data[i].data,4u,NULL);
        }
		Extractor_input_blob_name(&ex,pcnnFinger->inputlayer[i], &in);
	}

   Mat out1 = Mat_default_init();
   Mat out2 = Mat_default_init();
   Mat out3 = Mat_default_init();
    switch (pcnnFinger->outputlayernum)
    {    
        Mat* pout = NULL;
    case 1:
         Extractor_extract_blob_name(&ex,pcnnFinger->outputlayer[0], &pout);
         out1 = Mat_clone(pout,NULL);
         break;
    case 2:
         
         Extractor_extract_blob_name(&ex,pcnnFinger->outputlayer[0], &pout);
         out1 = Mat_clone(pout,NULL);
         Extractor_extract_blob_name(&ex,pcnnFinger->outputlayer[1], &pout);
         out2 = Mat_clone(pout,NULL);
         break;
    case 3:
         Extractor_extract_blob_name(&ex,pcnnFinger->outputlayer[0], &pout);
         out1 = Mat_clone(pout,NULL);
         Extractor_extract_blob_name(&ex,pcnnFinger->outputlayer[1], &pout);
         out2 = Mat_clone(pout,NULL);
         Extractor_extract_blob_name(&ex,pcnnFinger->outputlayer[2], &pout);
         out3 = Mat_clone(pout,NULL);
         break;
    default:
        // cout << "output layer number error:" << pcnnFinger->outputlayernum << endl;
        break;
    }

    // cout << "output size:" << out.w*out.h*out.c << endl;

    float* feature = (float*)malloc((out1.cstep * out1.c* sizeof(float))+(out2.cstep * out2.c* sizeof(float))+(out3.cstep * out3.c* sizeof(float)));
    float* poutdata1 = (float*)out1.data;
    float* pfeatureMove = feature;
    for (int j = 0; j < out1.cstep * out1.c; j++) {
        pfeatureMove[j] = poutdata1[j];
    }

    float* poutdata2 = (float*)out2.data;
    pfeatureMove = pfeatureMove+(out1.cstep * out1.c);
    for (int j = 0; j < out2.cstep * out2.c; j++) {
        pfeatureMove[j] = poutdata2[j];
    }

   float* poutdata3 = (float*)out3.data;
    pfeatureMove = pfeatureMove+(out2.cstep * out2.c);
    for (int j = 0; j < out3.cstep * out3.c; j++) {
        pfeatureMove[j] = poutdata3[j];
    }
    
    *out1lenth= (out1.cstep * out1.c * sizeof(float));
    *out2lenth = (out2.cstep * out2.c * sizeof(float));
    *out3lenth = (out3.cstep * out3.c * sizeof(float));
    *outbuf = feature;
    return 0;
}