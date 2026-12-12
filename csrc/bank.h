#ifndef BANK_H
#define BANK_H
#include <stdint.h>
#include <string.h>
enum { RECENT=7, NSLOT=28, S1=12 };
typedef struct { uint8_t val[28], pt[28]; } Banks;
/* pt=0 empty, 1..5 denote the current image of the insertion marker. */
static inline void advance(Banks *b, unsigned t, int stationary) {
    for (int l=0;l<2;l++) {
        int start=l?12:0, end=l?28:12;
        int a=1+(l?((t>>2)&3):(t&3));
        if (!stationary) for(int j=start;j<end;j++) {
            int p=b->pt[j];
            b->pt[j]=(uint8_t)(p+(p==a)-(p==a+1));
        }
        for(int j=start+6;j>start;j--) {
            b->val[j]=b->val[j-1]; b->pt[j]=b->pt[j-1];
        }
        int k=start+7+(l?(t^(t>>4))%9:t%5);
        b->val[start]=b->val[k]=(uint8_t)t;
        b->pt[start]=b->pt[k]=(uint8_t)(1+((t>>(l?1:2))%5));
    }
}
static inline int gate_id(const Banks *b,int j) {
    return j*6+((b->val[j]&32)?b->pt[j]-1:5);
}
#endif
