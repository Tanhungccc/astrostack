#include <stdio.h>

int square(int p1); // function prototype
int cube(int p1); // function prototype


int main(void){
    printf("Enter interval [a,b]: ");
    int num1=0, num2=0;
    scanf("%d %d",&num1,&num2);
    printf("number   square   cube\n");
    for (int i=num1; i<=num2; i++){
        
        printf("%-10d %-8d %d\n",i,square(i),cube(i));// function call - passing the value of i as an argument to the square and cube functions
    }
    return 0;
}


int square(int p1) {
  return p1 * p1;
}
int cube(int p1) {
  return p1 * p1 * p1;
}