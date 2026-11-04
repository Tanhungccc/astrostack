#include <stdio.h>

int main(){
    printf("input three side of triangle: ");
    int a=0, b=0, c=0;
    scanf("%d %d %d",&a,&b,&c);
    (a==b && b==c) ? printf("equilateral triangle") : (a==b || b==c || a==c) ? printf("isosceles triangle") : printf("scalene triangle");
    return(0);
}