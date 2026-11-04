#include <stdio.h>
int sumTo(int n);
int main (void){
   printf("Enter N: ");
   int a=0 ;
   scanf("%d",&a);
   printf("Sum from 1 to %d = %d",a,sumTo( a));
return 0;
}
   int sumTo(int n){
      return n >= 0 ? (n*(n+1))/2 : -(n*(n+1))/2;
   
   }