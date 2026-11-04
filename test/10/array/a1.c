#include <stdio.h>

int main(){
    int arr[7]={91, 78, 63, 40, 85, 70, 55};
    int a=0,b=0,c=0,d=0;
    for (int i=0; i<7; i++){
        if (arr[i]>=85){
            a++;
           
        }else if (70 <= arr[i]){
            b++;
            
        }else if (50<= arr[i]){
            c++;
            
        }else if (arr[i]<50){
            d++;
            
        }else
            printf("error");
    }
    printf("A: %d\n",a);
    printf("B: %d\n",b);
    printf("C: %d\n",c);
    printf("D: %d\n",d);
    return 0;
}
