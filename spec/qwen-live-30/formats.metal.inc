template<class Body> inline void sc_formats(uint format, Body body) {
 switch(format){
 default:
#define SC(F) case F::Id: body(F());break;
 SC(FmtQ4K) SC(FmtIQ2S) SC(FmtIQ3S) SC(FmtIQ3XXS) SC(FmtIQ4NL) SC(FmtIQ4XS) SC(FmtQ20) SC(FmtQ5K) SC(FmtQ6K) SC(FmtQ80) SC(FmtBF16)
#undef SC
 }
}
