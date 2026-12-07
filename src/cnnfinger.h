#ifndef NCNN_CNNFINGER_H
#define NCNN_CNNFINGER_H
#ifdef __cplusplus
extern "C" {
#endif
#include "mat.h"
typedef void* cnnfinger_handle;
typedef struct _inputrawdata {
	int height;
	int width;
	int channel;
	int datatype;
	void* data;
}inputrawdata;
typedef struct _inputdata {
	int type[3];
	int count;
	inputrawdata data[3];
}inputdata;
cnnfinger_handle cnnfinger_init(const char* model_path, const char* model_name, const char *inputname, const char *outputname, int embing_size);
void cnnfinger_deinit(cnnfinger_handle cf);
int  cnnfinger_get_mat_feature(cnnfinger_handle cf,const Mat* bgr,void**outbuf,int *outbuflenth);
int  cnnfinger_get_raw_feature2(cnnfinger_handle cf, inputdata* inbuf, void**outbuf, int *out1lenth, int *out2lenth, int *out3lenth);
int  cnnfinger_get_raw_feature(cnnfinger_handle cf,void* inbuf,int inbuf_x,int inbuf_y,void**outbuf,int *outbuflenth);
cnnfinger_handle cnnfinger_init2(const char* model_path, const char* model_name, const char *inputname1, const char *inputname2, const char *inputname3, const char *outputname1,const char *outputname2, const char *outputname3,  int embing_size);
#ifdef __cplusplus
}
#endif
#endif