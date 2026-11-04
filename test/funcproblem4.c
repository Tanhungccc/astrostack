#include <stdio.h>

int max3(int a, int b, int c);
int max2(int a, int b);

int main()  {
    int i1, i2, i3;
    printf("enter the first integer: ");
    scanf("%d", &i1);
    printf("enter the second integer: ");
    scanf("%d", &i2);
    printf("enter the third integer: ");
    scanf("%d", &i3);
    printf("Larger = %d\n", max3(i1,i2,i3)) ;
    return 0;

}

int max2(int a, int b) { // function to find the maximum of two integers - int a, int b are the parameters of the function - arguments - ko đặt tên trùng với local variable names in the main function 
    return a< b ? b : a;
}
int max3(int a, int b, int c) {
    return max2(max2(a,b),c); // function call - passing the values of a, b, and c as arguments to the max2 function
    // duma đoạn này hay vcl xD
}