#####################################################################
## file        : test makefile for build current dir .cpp          ##
## author      :                                                   ##
## date-time   :                                                   ##
#####################################################################
 
CC      = gcc
CPP     = g++
RM      = rm -rf
 
## debug flag
DBG_ENABLE = 1
BUILDEXE = 1
## source file path
mkfile_path := $(abspath $(lastword $(MAKEFILE_LIST)))
SRC_PATH := $(patsubst %/, %, $(dir $(mkfile_path)))
$(warning $(SRC_PATH))

## target exec file name
TARGET     := $(SRC_PATH)/testncnn
ifneq  (1, ${BUILDEXE}) 
TARGET     := $(SRC_PATH)/getncnn.so
endif
## get all source files
SRCS         += $(wildcard $(SRC_PATH)/lib/*.c)
SRCS         += $(wildcard $(SRC_PATH)/src/*.c)
SRCS         += $(wildcard $(SRC_PATH)/src/layer/*.c) 
SRCS         += $(wildcard $(SRC_PATH)/src/layer/x86/*.c)
#SRCS         += $(wildcard ./fptest/*.c)
## all .o based on all .c
CPP_SRCS = $(SRC_PATH)/src/main.cpp
OBJS        := $(SRCS:.c=.o)
OBJS := $(notdir $(OBJS))
OBJS += main.o
## need libs, add at here
# LIBS := opencv_core stdc++ pthread z opencv_highgui libjpeg libpng
LIBS := m stdc++

## used headers  file path
INCLUDE_PATH := $(SRC_PATH)/include/ncnn $(SRC_PATH)/include $(SRC_PATH)/opencv/include $(SRC_PATH)/src $(SRC_PATH)/src/layer $(SRC_PATH)/lib
LIBRARY_PATH := ./opencv/lib
 
## debug for debug info, when use gdb to debug
ifeq (1, ${DBG_ENABLE}) 
CFLAGS += -D_DEBUG -O0 -g -DDEBUG=1
endif
ifeq (0, ${DBG_ENABLE}) 
CFLAGS +=  -O2 -fopenmp
endif
 
## get all include path
CFLAGS  += $(foreach dir, $(INCLUDE_PATH), -I$(dir))
 
## get all library path
LDFLAGS += $(foreach lib, $(LIBRARY_PATH), -L$(lib))
 
## get all librarys
LDFLAGS += $(foreach lib, $(LIBS), -l$(lib))
 
## c++11 support
CFLAGS += -fPIC
#CFLAGS += -DUSE_CDFINGER_CNN
ifneq  (1, ${BUILDEXE}) 
BUILDSO := $(CC) $(CFLAGS) -Wl,--gc-sections -ffunction-sections -fdata-sections -shared -g -o $(TARGET) $(OBJS) $(LDFLAGS)
endif
ifeq  (1, ${BUILDEXE}) 
BUILDSO := $(CC) $(CFLAGS) -o $(TARGET) $(OBJS) $(LDFLAGS)
endif
all: build
 
build:
	$(CC) -c $(CFLAGS) $(SRCS)
	$(CPP) -c $(CFLAGS) -std=c++11 $(CPP_SRCS)
	$(BUILDSO)
	$(RM) $(OBJS)
 
clean:
	$(RM) $(OBJS) $(TARGET)
