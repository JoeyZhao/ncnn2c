#include "stdio.h"

#include "cnnfinger.h"

#include <string.h>
//#include <android/log.h>
#include <math.h>
#include <algorithm>
#include <fstream>
#include <vector>
#define TAG "xxx"
#if (defined __linux)
#include <dirent.h>
#include <dlfcn.h>
#include <sys/time.h>
#ifdef __ANDROID__
#include <android/log.h>
#include <math.h>
#define LOGE(...) ((void)__android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__))
#define LOGD(...) ((void)__android_log_print(ANDROID_LOG_DEBUG, TAG, __VA_ARGS__))
static char modelsPath[] = "/data/testncnn/models";
static char testbmppath[] = "/data/testncnn/models/q-60-a-100-pts-250-fc-8-des--0.070789.bmp";
#else
#define LOGD(...) printf( __VA_ARGS__)
#define LOGE(...) printf( __VA_ARGS__)
static char modelsPath[] = "/home/joey/workspace/fpcnn_cut/models";
static char testbmppath[] = "/home/joey/workspace/ncnnxmfinger/xmfinger/cls_01325_success.bmp";
#endif
#elif (defined _WIN32)
#include <time.h>
#include <string.h>
#define LOGD(...) printf( __VA_ARGS__)
#define LOGE(...) printf( __VA_ARGS__)
static char modelsPath[] = "D:\\algorithm\\models";
static char testbmppath[] = "/home/joey/workspace/ncnnxmfinger/xmfinger/cls_01325_success.bmp";
#endif

static int64_t getwstime() {
#if (defined __linux)
    struct timeval tv;
    gettimeofday(&tv, NULL);
    // printf("second:%ld\n",tv.tv_sec);  //秒
    // printf("millisecond:%ld\n",tv.tv_sec*1000 + tv.tv_usec/1000);  //毫秒
    return tv.tv_sec * 1000000 + tv.tv_usec;
#elif (defined _WIN32)
	return time(NULL);
#else
	return 0;
#endif
}

double calculSimilar(std::vector<float> &v1, std::vector<float> &v2) {
    if (v1.size() != v2.size() || !v1.size())
        return 0;
    double ret = 0.0, mod1 = 0.0, mod2 = 0.0;
    for (std::vector<double>::size_type i = 0; i != v1.size(); ++i) {
        ret += v1[i] * v2[i];
        mod1 += v1[i] * v1[i];
        mod2 += v2[i] * v2[i];
    }
    return ret / sqrt(mod1) / sqrt(mod2);
}
cnnfinger_handle det_handle1;
cnnfinger_handle det_handle2;
cnnfinger_handle roi_handle1;
cnnfinger_handle roi_handle2;
void Normalize_L2(float* input, float* output, int width, int height)
{
	if (input == NULL || output == NULL)
		return;

	int i;
	float total = 0;
	for (i = 0; i < width * height; ++i)
	{
		total += input[i] * input[i];
	}

	if (total == 0)
		return;

	total = sqrt(total);

	for (i = 0; i < width * height; ++i)
	{
		output[i] = input[i] / total;
	}
}

void init_inputrawdata(inputrawdata *rawdata, void* data, int width, int height, int channel, int datatype)
{
	rawdata->height = height;
	rawdata->width = width;
	rawdata->channel = channel;
	rawdata->datatype = datatype;
	rawdata->data = malloc(height * width * channel * datatype);
	memcpy(rawdata->data, data, height * width * channel * datatype);
}
void Free_inputrawdata(inputrawdata* inputdata)
{
	if (NULL != inputdata->data)
	{
		free(inputdata->data);
		inputdata->data = NULL;
	}
}
int FpNet_initHandle()
{
	int ret = 0;

	det_handle1 = cnnfinger_init2("./models/det", "FingerPrint", "data", NULL, NULL, "146", "158", NULL, 2048);
	det_handle2 = cnnfinger_init2("./models/det", "FingerPrint", "coord1", NULL, NULL, "crop2", NULL, NULL, 2048);
	roi_handle1 = cnnfinger_init2("./models/roi", "FingerPrint", "data", "coord1", NULL, "roialign1", NULL, NULL, 2048);
	roi_handle2 = cnnfinger_init2("./models/roi", "FingerPrint", "data", "coord1", "noop1", "per1", NULL, NULL, 2048);

	if (det_handle1 == NULL)
		ret -= 1;
	if (det_handle2 == NULL)
		ret -= 1;
	if (roi_handle1 == NULL)
		ret -= 1;
	if (roi_handle2 == NULL)
		ret -= 1;

	return ret;
}

int FpNet_deinitHandle()
{
	if (det_handle1)
		cnnfinger_deinit(det_handle1);//??
	if (det_handle2)
		cnnfinger_deinit(det_handle2);
	if (roi_handle1)
		cnnfinger_deinit(roi_handle1);
	if (roi_handle2)
		cnnfinger_deinit(roi_handle2);
	return 0;
}

void FpNetgetFeature(uint8_t* img, int width, int height, int32_t* featurenum, float** feacoor, float** des)
{
	if (NULL == img)
		return;
	
	int i, j, k, m, n;
	float* rawdata = (float*)malloc(width * height * sizeof(float));
	void *outbuf = NULL;
	int outbuflenth = 0;

	//Normalize_image_uint8(img, rawdata, width, height, 0, 1);

	inputdata RawData;
	RawData.count = 1;
	RawData.type[0] = 3;
	init_inputrawdata(&RawData.data[0], img, width, height, 1, sizeof(float));
	int outleng1, outleng2, outleng3;
	cnnfinger_get_raw_feature2(det_handle1, &RawData, &outbuf, &outleng1, &outleng2, &outleng3);
	Free_inputrawdata(&RawData.data[0]);
	free(rawdata);

	float mesh_y[22 * 22] = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21 };
	float mesh_x[22 * 22] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21 };

	//feat_map
	float feat_map[256 * 22 * 22];

	for (int j = 0; j < 256 * 22 * 22; j++) {
		feat_map[j] = ((float*)outbuf)[j];
	}

	//pos_map
	float* out_pos = (float*)malloc(outleng2);
	memcpy(out_pos, (uint8_t*)outbuf + outleng1, outleng2);

	int OutLength2 = outleng2 >> 3;//channel?2,???float????
	float pos_map[2 * 22 * 22];
	for (i = 0; i < OutLength2; i++)
	{
		pos_map[i] = out_pos[i] - 0.5 + mesh_y[i];
		pos_map[i + OutLength2] = out_pos[i + OutLength2] - 0.5 + mesh_x[i];
	}
	free(out_pos);

	inputdata RawData2;
	RawData2.count = 1;
	RawData2.type[0] = 3;
	init_inputrawdata(&RawData2.data[0], pos_map, 22, 22, 2, sizeof(float));
	free(outbuf); outbuf = NULL;
	cnnfinger_get_raw_feature2(det_handle2, &RawData2, &outbuf, &outleng1, &outleng2, &outleng3);
	Free_inputrawdata(&RawData2.data[0]);

	float out_coord[16 * 16 * 2] = {0};
	memcpy(out_coord, outbuf, outleng1);

	float det_output_x[256];
	float det_output_y[256];
	int idx = 0;
	for (int j = 0; j < 256; j++) {
		det_output_y[idx] = out_coord[j] * 8;
		det_output_x[idx] = out_coord[j + 256] * 8;
		//cout << "x[" << j << "]" << det_output->x[idx] << endl;
		idx++;
	}

	*feacoor = (float*)malloc(256 * 2 * sizeof(float));
	for (int j = 0; j < 256; j++) 
	{
		*(*feacoor + 2 * j) = det_output_y[j];
		*(*feacoor + 2 * j + 1) = det_output_x[j];
	}

	*des = (float*)malloc(256 * 128 * sizeof(float));
	for (int k = 0; k < 256; k++) {
		float* tempdes = *des + k * 128;

		float input_pts[4] = { 0 };
		//input_pts[0] = 0;
		input_pts[0] = det_output_x[k] / 8 - 2.5; //x0
		input_pts[1] = det_output_y[k] / 8 - 2.5; //y0
		input_pts[2] = det_output_x[k] / 8 + 2.5; //x1
		input_pts[3] = det_output_y[k] / 8 + 2.5; //y1

		inputdata RawData3;
		RawData3.count = 2;
		RawData3.type[0] = 3;
		RawData3.type[1] = 1;
		init_inputrawdata(&RawData3.data[0], feat_map, 22, 22, 256, sizeof(float));
		init_inputrawdata(&RawData3.data[1], input_pts, 1, 1, 4, sizeof(float));
		free(outbuf); outbuf = NULL;
		cnnfinger_get_raw_feature2(roi_handle1, &RawData3, &outbuf, &outleng1, &outleng2, &outleng3);
		Free_inputrawdata(&RawData3.data[0]);
		Free_inputrawdata(&RawData3.data[1]);

		float roi_feat[5 * 5 * 256] = { 0 };
		int index = 0;
		int index2 = 0;

		for (int q = 0; q < 256; q++) 
		{
			for (int i = 0; i < 25; i++) 
			{
				roi_feat[index2] = ((float*)outbuf)[index];
				index++;
				index2++;
			}
			if (index == (25 + 28 * q)) 
			{
				index = index + 3;
			}
		}

		inputdata RawData4;
		RawData4.count = 1;
		RawData4.type[0] = 3;
		RawData4.type[1] = 1;
		RawData4.type[2] = 3;
		init_inputrawdata(&RawData4.data[0], feat_map, 22, 22, 256, sizeof(float));
		init_inputrawdata(&RawData4.data[1], input_pts, 1, 1, 4, sizeof(float));
		init_inputrawdata(&RawData4.data[2], roi_feat, 5, 5, 256, sizeof(float));
		free(outbuf); outbuf = NULL;
		cnnfinger_get_raw_feature2(roi_handle2, &RawData4, &outbuf, &outleng1, &outleng2, &outleng3);
		Free_inputrawdata(&RawData4.data[0]);
		Free_inputrawdata(&RawData4.data[1]);
		Free_inputrawdata(&RawData4.data[2]);

		memcpy(tempdes, outbuf, outleng1);

		float a_data[128] = { 0.152748, 0.210249, -0.0378526, -0.0442649, -0.0902418, 0.378505, -0.0641083, -0.248535, -0.19573, -0.0322519, 0.386882, -0.0701023, 0.60478, 0.191255, 0.0893999, -0.390035, 0.108246, -0.238252, -0.0380446, 0.0675338, -0.123469, -0.132366, 0.129534, -0.28472, -0.342702, 0.032494, -0.241707, -0.0185795, 0.0626684, 0.25163, -0.031253, 0.243134, 0.165429, 0.139975, 0.11106, 0.375406, -0.103239, -0.0805837, -0.234863, -0.214592, 0.191833, 0.232229, -0.099448, -0.00859319, 0.0927673, -0.116902, 0.149032, 0.0188337, -0.413548, -0.226052, 0.0566219, 0.0560112, 0.0404171, 0.118554, -0.0337554, 0.181841, 0.117874, 0.0696358, 0.275537, 0.0286397, -0.194889, -0.411842, 0.175748, 0.0577461, -0.225585, 0.1355, 0.348397, 0.135457, 0.127249, -0.316427, -0.0944099, -0.197473, 0.0910043, -0.212175, 0.106703, 0.158804, 0.000784507, 0.27846, 0.183799, 0.164129, 0.110024, -0.296269, -0.199477, -0.025433, 0.0199656, 0.0169012, -0.00524743, 0.105861, -0.282932, -0.0719647, -0.205147, -0.184114, 0.328393, -0.106618, -0.0429845, 0.272275, 0.428062, 0.359675, 0.280904, -0.0288857, 0.277648, -0.0505249, 0.220865, 0.0027724, -0.0457192, -0.316553, -0.0140345, -0.0354014, -0.0961671, -0.0053107, -0.14496, 0.206266, -0.217003, -0.179783, 0.185879, -0.178243, 0.115181, 0.0465916, 0.0660099, 0.0148043, -0.177166, 0.577421, -0.137932, 0.225918, 0.183463, -0.282215, -0.0106744, 0.194534 };
		float b_data[128] = { 0.866812, 0.406703, 0.871653, 0.42869, 0.954989, 0.901068, 0.241348, 0.886682, 0.838758, 0.343008, 0.276899, 0.185576, 0.559907, 0.66121, 0.964645, 0.211452, 0.292503, 0.912652, 0.91978, 0.282212, 0.161508, 0.957892, 0.186748, 0.230841, 0.873421, 0.809615, 0.875745, 1.02767, 0.221722, 1.0772, 0.568494, 0.914392, 0.552169, 0.444577, 0.628616, 0.92244, 0.96855, 0.571965, 0.22606, 0.802751, 0.199273, 0.174893, 0.313125, 0.907374, 0.963618, 0.849563, 0.21214, 0.122754, 0.958853, 0.28133, 1.02362, 0.803165, 0.149319, 0.531672, 0.13754, 0.738876, 0.179333, 0.207613, 1.0578, 0.196508, 0.351481, 0.583027, 0.23327, 0.861088, 0.830471, 0.962449, 0.373562, 1.02838, 0.243424, 0.576885, 0.507669, 0.792579, 0.749559, 0.766697, 0.452387, 0.218775, 1.05036, 0.598327, 0.921922, 0.980483, 1.07596, 0.415207, 1.03713, 0.701779, 0.251106, 0.30949, 0.416694, 0.77983, 0.237805, 0.194592, 0.847327, 0.284821, 0.857413, 0.966726, 0.662673, 0.810058, 0.508876, 0.942808, 0.157973, 0.426031, 0.626306, 0.82772, 0.223735, 1.1126, 0.99629, 0.236656, 0.411513, 0.29118, 0.201175, 0.723267, 0.831683, 1.01442, 0.516485, 0.952172, 0.959988, 0.248266, 0.30796, 0.934314, 0.878394, 0.244753, 0.226787, 1.03608, 0.388658, 0.887947, 0.191557, 0.217845, 0.956006, 0.270422 };

		for (int i = 0; i< 128; i++) {
			tempdes[i] = tempdes[i] * b_data[i] + a_data[i];
		}
		Normalize_L2(tempdes, tempdes, 128, 1);
	}

	*featurenum = 256;

	free(outbuf);
}
int xxxxxmain(int argc, char **argv) {
    struct dirent **namelist;
    char imagepath[100] = {0}; //"./0001.bmp";//Similarity score:0.966645
    char cmpimagepath[100] = {0};
    printf("main start reand models");

    // Config model folder.
    void *des_cnn_handle = NULL;
    void *det_cnn_handle = NULL;
    float desoutFeature[128] = {0};
    // float detoutFeature1[929280*4]= {0};
    float *detoutFeature1 = NULL;

    float outFeature2[512] = {0.0f};
    float outFeature3[512] = {0.0f};
    float des_data[40 * 40] = {0.0f};
    float det_data[176 * 176] = {0.0f};
    int i;
    int length;
    int64_t endws;
    int64_t startws;
    /*des.txt 为1个40*40的数据，即一个patch */
#if (defined __linux)
#if (defined __ANDROID__)
    char modelsPath[100] = {"./models"};
    std::ifstream desin("./models/des.txt");
    std::ifstream detin("./models/det.txt");
    

#else
    char modelsPath[100] = {"../models"};
    std::ifstream desin("../models/des.txt");
    //std::ifstream detin("../models/det.txt");
    std::ifstream detin("../models/unet_176.txt");
#endif
#elif (defined _WIN32)
    char modelsPath[100] = {"D:\\algorithm\\models"};
    std::ifstream desin("D:\\algorithm\\models\\des.txt");
    // std::ifstream detin("/data/ncnntest/models/det.txt");
#endif
    for (int i = 0; i < 40 * 40; i++) {
        desin >> des_data[i];
    }
    desin.close();
    // cnn_handle = ncnn_init(modelsPath,"XmFinger");
    // des_cnn_handle = cnnfinger_init(modelsPath, "des", "data", "output", 128);
    // LOGD("get before");
    // startws = getwstime();
    // unsigned char* outbuf;
    // for (i = 0; i < 100; i++) {
    //     cnnfinger_get_raw_feature(des_cnn_handle, des_data, 40,40,(void**)&outbuf, &length);
	// 	free(outbuf);
    // }
    //  endws = getwstime();
    // LOGD("end des,%ld ws,%d times. \n", endws - startws, i);
    /*-------------------------des-----------------------------------*/
      /*------------------------det------------------------------------*/
    	for (i = 0; i < 176*176; i++)
    	{
    		detin >> det_data[i];
    	}
    	detin.close();
    	//cnn_handle = ncnn_init(modelsPath,"XmFinger");
    	det_cnn_handle = cnnfinger_init(modelsPath,"FingerPrint","data","116",512);
    	LOGD("get before");
    	 startws =  getwstime();
    	for(i=0;i<1;i++)
    	{
         cnnfinger_get_raw_feature(det_cnn_handle, det_data,176,176,(void**)&detoutFeature1,&length);
    	}
    	 endws =  getwstime();
    	LOGD("end det,%ld ws,%d times. \n",endws-startws,i);
    	//ncnn_get_feature_form_bmp(cnn_handle, bmp2RootPath,outFeature1);

    	// float *temp = feat1.data();
        std::vector<float> feat1(detoutFeature1, detoutFeature1+929280);
    	//std::vector<float> feat2(outFeature1, outFeature1+2048);

        //double aa = calculSimilar(feat1, feat2);

    // cnnfinger_deinit(des_cnn_handle);
    cnnfinger_deinit(det_cnn_handle);
    return 0;
}

	int main()
	{
		FpNet_initHandle();
		float data[176 * 176];
		/*det.txt ?1*1*176*176???,?????????*/
		std::ifstream in("./models/unet_176.txt");
		for (int i = 0; i < 176 * 176; i++)
		{
			in >> data[i];
		}
		in.close();

		//Mat imV2 = imread("C:\\Users\\anker\\Desktop\\??1\\bg.bmp", IMREAD_GRAYSCALE);
		float* feacoor = NULL;
		float* des = NULL;
		int32_t nPtsNum = 0;
		FpNetgetFeature((uint8_t*)data, 176, 176, &nPtsNum, &feacoor, &des);


		if (NULL != des)
		{
			free(des); des = NULL;
		}
		if (NULL != feacoor)
		{
			free(feacoor); feacoor = NULL;
		}

		FpNet_deinitHandle();
		return 0;

	}
