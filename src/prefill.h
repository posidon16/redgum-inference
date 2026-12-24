#pragma once
#include "trunk.h"
namespace ds {
void matrix_product(const U* inputs,const U* weight,U* out,int n,int rows,int width,int tile,Stream s,int xs=0,int ys=0,int bs=0);
void gather_expert(const B*,U*,const U*,const int*,U*,int,Stream);
void scatter_expert(const U*,const U*,U*,const int*,int,Stream);
void expand_mx(const B* packed,U* out,int rows,int width,Stream s);
}

