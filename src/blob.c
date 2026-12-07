#include "blob.h"
void Blob_init(void* p)
{
   Blob *pbb = (Blob*)p;
   pbb->producer = -1;
   pbb->consumers = vector_create(sizeof(int), NULL, NULL);
   return;
}
void Blob_deinit(void* ptr)
{
   Blob *pbb = (Blob*)ptr;
   pbb->producer = -1;
   vector_release(pbb->consumers);
   return;
}