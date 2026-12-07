#ifndef __FP_UITL_H__
#define __FP_UITL_H__
#include <stdint.h>

#ifndef __cplusplus
#define false 0
#define true 1
typedef uint8_t bool;
#endif

#ifndef MIN
#define MIN(a, b) ((a) > (b) ? (b) : (a))
#endif

#ifndef MAX
#define MAX(a, b) ((a) < (b) ? (b) : (a))
#endif
#ifndef PLUS
#define PLUS(a, b) a + b
#endif
#ifndef MINUS
#define MINUS(a, b) a - b
#endif
#ifndef MULTIPLIES
#define MULTIPLIES(a, b) a *b
#endif
#ifndef DIVIDES
#define DIVIDES(a, b) a / b
#endif

#endif
